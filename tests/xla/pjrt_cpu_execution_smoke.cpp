#include "eshkol/backend/xla/pjrt_client.h"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

namespace {

int fail(const std::string& msg) {
    std::cerr << "FAIL: " << msg << "\n";
    return 1;
}

int run_single_device(const std::string& plugin_path) {
    std::string err;
    auto plugin = eshkol::xla::PjrtPlugin::load(plugin_path, &err);
    if (!plugin) return fail("PjrtPlugin::load failed: " + err);

    auto client = eshkol::xla::PjrtClient::create(plugin.get(), &err);
    if (!client) return fail("PjrtClient::create failed: " + err);

    auto addressable = client->addressableDevices();
    if (addressable.empty()) return fail("no addressable PJRT devices found");

    const std::string mlir = R"MLIR(
module @eshkol_pjrt_single_device {
  func.func @main(%arg0: tensor<2xf64>, %arg1: tensor<2xf64>) -> tensor<2xf64> {
    %0 = stablehlo.add %arg0, %arg1 : tensor<2xf64>
    return %0 : tensor<2xf64>
  }
}
)MLIR";

    auto* exec = client->compile(mlir, "mlir", 1, &err);
    if (!exec) return fail("single-device compile failed: " + err);

    std::vector<int> exec_devs;
    auto dev_status = client->executableDevices(exec, &exec_devs);
    if (!dev_status.ok() || exec_devs.size() != 1) {
        client->destroyExecutable(exec);
        return fail("executableDevices failed or did not return 1 device: " + dev_status.message());
    }

    const double a[2] = {10.0, 20.0};
    const double b[2] = {3.0, 4.0};
    auto* buf_a = client->bufferFromHost(a, eshkol::xla::PjrtElementType::kF64, {2}, exec_devs[0], &err);
    auto* buf_b = client->bufferFromHost(b, eshkol::xla::PjrtElementType::kF64, {2}, exec_devs[0], &err);
    if (!buf_a || !buf_b) {
        if (buf_a) client->destroyBuffer(buf_a);
        if (buf_b) client->destroyBuffer(buf_b);
        client->destroyExecutable(exec);
        return fail("bufferFromHost failed: " + err);
    }

    std::vector<PJRT_Buffer*> outs;
    auto exec_status = client->execute(exec, {buf_a, buf_b}, outs);
    client->destroyBuffer(buf_a);
    client->destroyBuffer(buf_b);
    if (!exec_status.ok() || outs.size() != 1) {
        for (auto* o : outs) client->destroyBuffer(o);
        client->destroyExecutable(exec);
        return fail("single-device execute failed: " + exec_status.message());
    }

    double out[2] = {0.0, 0.0};
    auto read_status = client->bufferToHost(outs[0], out, sizeof(out));
    client->destroyBuffer(outs[0]);
    client->destroyExecutable(exec);
    if (!read_status.ok()) return fail("bufferToHost failed: " + read_status.message());

    if (std::fabs(out[0] - 13.0) > 1e-12 || std::fabs(out[1] - 24.0) > 1e-12) {
        return fail("single-device result mismatch: got [" + std::to_string(out[0]) + ", " + std::to_string(out[1]) + "]");
    }

    std::cout << "PASS: PJRT CPU single-device execution verified on "
              << addressable[0].kind << " (" << out[0] << ", " << out[1] << ")\n";
    return 0;
}

int run_multi_device(const std::string& plugin_path) {
    std::string err;
    auto plugin = eshkol::xla::PjrtPlugin::load(plugin_path, &err);
    if (!plugin) return fail("PjrtPlugin::load failed: " + err);

    auto client = eshkol::xla::PjrtClient::create(plugin.get(), &err);
    if (!client) return fail("PjrtClient::create failed: " + err);

    auto addressable = client->addressableDevices();
    if (addressable.size() < 2) {
        return fail("expected >=2 addressable host devices (set XLA_FLAGS=--xla_force_host_platform_device_count=2), got " +
                    std::to_string(addressable.size()));
    }

    const std::string mlir = R"MLIR(
module @eshkol_pjrt_multi_device {
  func.func @main(%arg0: tensor<2xf64>) -> tensor<2xf64> {
    %0 = "stablehlo.all_reduce"(%arg0) ({
    ^bb0(%lhs: tensor<f64>, %rhs: tensor<f64>):
      %sum = stablehlo.add %lhs, %rhs : tensor<f64>
      stablehlo.return %sum : tensor<f64>
    }) {
      replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>
    } : (tensor<2xf64>) -> tensor<2xf64>
    return %0 : tensor<2xf64>
  }
}
)MLIR";

    auto* exec = client->compile(mlir, "mlir", 2, &err);
    if (!exec) return fail("multi-device compile (num_replicas=2) failed: " + err);

    std::vector<int> exec_devs;
    auto dev_status = client->executableDevices(exec, &exec_devs);
    if (!dev_status.ok() || exec_devs.size() != 2 || exec_devs[0] == exec_devs[1]) {
        client->destroyExecutable(exec);
        return fail("executableDevices did not return 2 distinct devices: " + dev_status.message());
    }

    const double d0[2] = {10.0, 20.0};
    const double d1[2] = {3.0, 4.0};
    auto* b0 = client->bufferFromHost(d0, eshkol::xla::PjrtElementType::kF64, {2}, exec_devs[0], &err);
    auto* b1 = client->bufferFromHost(d1, eshkol::xla::PjrtElementType::kF64, {2}, exec_devs[1], &err);
    if (!b0 || !b1) {
        if (b0) client->destroyBuffer(b0);
        if (b1) client->destroyBuffer(b1);
        client->destroyExecutable(exec);
        return fail("multi-device bufferFromHost failed: " + err);
    }

    std::vector<std::vector<PJRT_Buffer*>> inputs = {{b0}, {b1}};
    std::vector<std::vector<PJRT_Buffer*>> outputs;
    auto exec_status = client->executeReplicated(exec, inputs, outputs);
    client->destroyBuffer(b0);
    client->destroyBuffer(b1);
    if (!exec_status.ok() || outputs.size() != 2 || outputs[0].size() != 1 || outputs[1].size() != 1) {
        for (auto& row : outputs) for (auto* o : row) client->destroyBuffer(o);
        client->destroyExecutable(exec);
        return fail("executeReplicated failed: " + exec_status.message());
    }

    double out0[2] = {0.0, 0.0};
    double out1[2] = {0.0, 0.0};
    auto r0 = client->bufferToHost(outputs[0][0], out0, sizeof(out0));
    auto r1 = client->bufferToHost(outputs[1][0], out1, sizeof(out1));
    client->destroyBuffer(outputs[0][0]);
    client->destroyBuffer(outputs[1][0]);
    client->destroyExecutable(exec);
    if (!r0.ok() || !r1.ok()) return fail("multi-device bufferToHost failed");

    if (std::fabs(out0[0] - 13.0) > 1e-12 || std::fabs(out0[1] - 24.0) > 1e-12 ||
        std::fabs(out1[0] - 13.0) > 1e-12 || std::fabs(out1[1] - 24.0) > 1e-12) {
        return fail("multi-device all_reduce mismatch");
    }

    std::cout << "PASS: XLA multi-device single-host all_reduce verified across "
              << addressable.size() << " devices (dev " << exec_devs[0] << " & dev " << exec_devs[1]
              << " -> [" << out0[0] << ", " << out0[1] << "])\n";
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        return fail("usage: pjrt_cpu_execution_smoke --single-device|--multi-device <plugin-path>");
    }
    const std::string mode = argv[1];
    const std::string plugin_path = argv[2];
    if (mode == "--single-device") return run_single_device(plugin_path);
    if (mode == "--multi-device") return run_multi_device(plugin_path);
    return fail("unknown mode: " + mode);
}
