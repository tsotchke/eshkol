/**
 * @file onnx_export.c
 * @brief Minimal ONNX model export for Eshkol tensor checkpoints.
 *
 * Writes tensors in ONNX protobuf wire format. No protobuf library needed —
 * the wire format is encoded manually. Supports:
 *   - Named tensors with double (float64) elements
 *   - Multi-dimensional shapes
 *   - ONNX opset 13+ compatible
 *
 * ONNX format: ModelProto → GraphProto → TensorProto (initializers)
 * Wire format: protobuf varint + length-delimited fields, written through the
 * shared wire primitives in inc/eshkol/core/protobuf_wire.h.
 *
 * Copyright (C) Tsotchke Corporation. MIT License.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#include "eshkol/core/protobuf_wire.h"
#include "eshkol/core/onnx_export.h"

/* Arena allocation */
#include "model_io_atomic.h"

/* ── Protobuf wire format ──
 * Sizes and bytes both come from inc/eshkol/core/protobuf_wire.h, so the
 * size pass and the write pass cannot disagree about a varint's length. */

#define PB_VARINT   ESHKOL_PB_WIRE_VARINT
#define PB_LENDELIM ESHKOL_PB_WIRE_LEN

/* Size of a tag followed by a varint value. */
static size_t pb_varint_field_size(uint32_t field, uint64_t value) {
    return eshkol_pb_tag_size(field, PB_VARINT) + eshkol_pb_varint_size(value);
}

/* Size of a tag and length prefix for a length-delimited payload of `len`
 * bytes, excluding the payload itself. */
static size_t pb_len_header_size(uint32_t field, uint64_t len) {
    return eshkol_pb_tag_size(field, PB_LENDELIM) + eshkol_pb_varint_size(len);
}

/* ONNX data types */
#define ONNX_DOUBLE 11   /* TensorProto.DataType.DOUBLE */
#define ONNX_FLOAT  1    /* TensorProto.DataType.FLOAT */

/* ── TensorProto encoding ── */

static int add_size(size_t* accumulated, size_t additional) {
    if (additional > SIZE_MAX - *accumulated) return 0;
    *accumulated += additional;
    return 1;
}

static int add_length_field(size_t* size, uint32_t field, size_t bytes) {
    return add_size(size, pb_len_header_size(field, bytes)) && add_size(size, bytes);
}

static size_t tensor_proto_size(const char* name, const int64_t* dims, int ndims,
                                const double* data, int64_t total) {
    if (ndims < 0 || (ndims && !dims) || total < 0 || (total && !data) ||
        (uint64_t)total > SIZE_MAX / sizeof(double)) return 0;
    size_t size = pb_varint_field_size(2, ONNX_DOUBLE);
    for (int i = 0; i < ndims; ++i) {
        if (dims[i] < 0 || !add_size(&size, pb_varint_field_size(1, (uint64_t)dims[i]))) return 0;
    }
    if (!add_length_field(&size, 10, (size_t)total * sizeof(double))) return 0;
    if (name && !add_length_field(&size, 8, strlen(name))) return 0;
    return size;
}

static size_t write_tensor_proto(uint8_t* buf, const char* name,
                                  const int64_t* dims, int ndims,
                                  const double* data, int64_t total) {
    size_t pos = 0;

    /* Field 1: dims */
    for (int i = 0; i < ndims; i++) {
        pos += eshkol_pb_write_tag(buf + pos, 1, PB_VARINT);
        pos += eshkol_pb_write_varint(buf + pos, (uint64_t)dims[i]);
    }

    /* Field 2: data_type = DOUBLE */
    pos += eshkol_pb_write_tag(buf + pos, 2, PB_VARINT);
    pos += eshkol_pb_write_varint(buf + pos, ONNX_DOUBLE);

    /* Field 10: double_data (packed) */
    size_t data_bytes = (size_t)total * sizeof(double);
    pos += eshkol_pb_write_tag(buf + pos, 10, PB_LENDELIM);
    pos += eshkol_pb_write_varint(buf + pos, data_bytes);
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    for (int64_t i = 0; i < total; ++i) {
        uint64_t bits;
        memcpy(&bits, data + i, sizeof(bits));
        for (unsigned byte = 0; byte < 8; ++byte)
            buf[pos + (size_t)i * 8 + byte] = (uint8_t)(bits >> (byte * 8));
    }
#else
    if (data_bytes) memcpy(buf + pos, data, data_bytes);
#endif
    pos += data_bytes;

    /* Field 8: name */
    if (name) {
        size_t name_len = strlen(name);
        pos += eshkol_pb_write_tag(buf + pos, 8, PB_LENDELIM);
        pos += eshkol_pb_write_varint(buf + pos, name_len);
        memcpy(buf + pos, name, name_len);
        pos += name_len;
    }

    return pos;
}

/* ── Public API ── */

/**
 * Export tensors to ONNX format.
 *
 * @param path Output file path
 * @param names Array of tensor names
 * @param dims Array of dimension arrays (one per tensor)
 * @param ndims Array of dimension counts
 * @param data Array of data pointers
 * @param totals Array of total element counts
 * @param n_tensors Number of tensors
 * @return 0 on success, -1 on failure
 */
int eshkol_onnx_export(const char* path,
                        const char** names,
                        const int64_t** dims,
                        const int* ndims,
                        const double** data,
                        const int64_t* totals,
                        int n_tensors) {
    if (!path || !names || !dims || !ndims || !data || !totals || n_tensors <= 0)
        return -1;

    const char* graph_name = "eshkol_graph";
    const size_t graph_name_len = strlen(graph_name);
    size_t graph_size = pb_len_header_size(2, graph_name_len) + graph_name_len;
    size_t* tensor_sizes = (size_t*)calloc((size_t)n_tensors, sizeof(*tensor_sizes));
    if (!tensor_sizes) return -1;
    for (int i = 0; i < n_tensors; ++i) {
        tensor_sizes[i] = tensor_proto_size(names[i], dims[i], ndims[i], data[i], totals[i]);
        if (!tensor_sizes[i] || !add_length_field(&graph_size, 5, tensor_sizes[i])) {
            free(tensor_sizes);
            return -1;
        }
    }
    const size_t opset_size = pb_varint_field_size(2, 13);
    size_t model_size = pb_varint_field_size(1, 7);
    if (!add_length_field(&model_size, 7, graph_size) || !add_length_field(&model_size, 8, opset_size)) {
        free(tensor_sizes);
        return -1;
    }
    uint8_t* buf = (uint8_t*)malloc(model_size);
    if (!buf) {
        free(tensor_sizes);
        return -1;
    }

    size_t pos = 0;

    /* ir_version = 7 */
    pos += eshkol_pb_write_tag(buf + pos, 1, PB_VARINT);
    pos += eshkol_pb_write_varint(buf + pos, 7);

    /* graph */
    pos += eshkol_pb_write_tag(buf + pos, 7, PB_LENDELIM);
    pos += eshkol_pb_write_varint(buf + pos, graph_size);

    /* graph.name (required by onnx.checker) */
    pos += eshkol_pb_write_tag(buf + pos, 2, PB_LENDELIM);
    pos += eshkol_pb_write_varint(buf + pos, graph_name_len);
    memcpy(buf + pos, graph_name, graph_name_len);
    pos += graph_name_len;

    /* graph.initializer (repeated TensorProto) */
    for (int i = 0; i < n_tensors; i++) {
        pos += eshkol_pb_write_tag(buf + pos, 5, PB_LENDELIM);
        pos += eshkol_pb_write_varint(buf + pos, tensor_sizes[i]);
        pos += write_tensor_proto(buf + pos, names[i], dims[i], ndims[i], data[i], totals[i]);
    }

    /* opset_import */
    pos += eshkol_pb_write_tag(buf + pos, 8, PB_LENDELIM);
    pos += eshkol_pb_write_varint(buf + pos, opset_size);
    pos += eshkol_pb_write_tag(buf + pos, 2, PB_VARINT);
    pos += eshkol_pb_write_varint(buf + pos, 13);

    free(tensor_sizes);
    eshkol_atomic_checkpoint_file_t file;
    if (pos != model_size || !eshkol_atomic_checkpoint_begin(&file, path)) {
        free(buf);
        return -1;
    }
    const int wrote = eshkol_atomic_checkpoint_write(&file, buf, pos) == pos;
    free(buf);
    if (!wrote) {
        eshkol_atomic_checkpoint_abort(&file);
        return -1;
    }
    return eshkol_atomic_checkpoint_commit(&file) ? 0 : -1;
}
