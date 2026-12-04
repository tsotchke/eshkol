/*
 * agent_http_client.c — libcurl-backed HTTP client.
 *
 * Provides Eshkol's stable synchronous and SSE HTTP ABI without linking the
 * full qLLM library.  Release builds use the pinned, packaged libcurl target;
 * this file is never replaced by an error-returning compatibility object.
 *
 * ABI mirrors the qLLM client (see header at top of http.esk):
 *   qllm_http_init/shutdown/has_ssl
 *   qllm_http_get(url, timeout_ms)
 *   qllm_http_post(url, headers[], hdr_count, body, body_len, timeout_ms)
 *   qllm_http_post_json(url, body, auth_header, timeout_ms)
 *   qllm_http_response_status/body/body_len/free
 *   qllm_http_error_string(code)
 *
 * Threading: libcurl's "easy" interface is per-thread. Each request
 * creates and destroys its own CURL handle so the FFI is safe to call
 * from multiple Eshkol threads concurrently.
 *
 * Memory ownership: every successful call returns a heap-allocated
 * response struct. Callers MUST invoke qllm_http_response_free() to
 * release it, otherwise the body buffer leaks. The body string is
 * NUL-terminated for compatibility with Eshkol's string operations
 * but body_len reports the actual byte count (binary-safe).
 */

#ifdef ESHKOL_HAVE_LIBCURL

#include "eshkol/agent_http.h"
#include "agent_http_internal.h"
#include "agent_sse_internal.h"

#include <curl/curl.h>
#include <errno.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Every request path of this client passes through the gate below before a
 * connection is attempted: an HTTP request is a network operation, and under a
 * policy that does not grant `network` it raises a catchable capability-denied
 * error instead of reaching the host. */
extern void eshkol_capability_enforce(const char* capability, const char* operation);

#define ESHKOL_HTTP_MAX_RESPONSE_BYTES ((size_t)256 * 1024 * 1024)

typedef struct qllm_http_response {
    int32_t  status;        /* HTTP status code, 0 if curl couldn't connect */
    char*    body;          /* malloc'd, NUL-terminated */
    int64_t  body_len;      /* byte count excluding terminator */
    char*    error;         /* malloc'd error string or NULL on success */
} qllm_http_response_t;

/* libcurl global init is required exactly once before any curl_easy_*.
 * We track init state under a mutex so concurrent http-init calls are
 * harmless. shutdown decrements a counter — only the last shutdown
 * call actually tears libcurl down, so a worker thread that stays
 * alive past the agent's main shutdown doesn't lose curl access. */
static pthread_mutex_t g_init_mutex = PTHREAD_MUTEX_INITIALIZER;
static int g_init_refs = 0;
static int g_active_requests = 0;
static int g_curl_initialized = 0;

static int acquire_curl_global(void) {
    int ok = 1;
    pthread_mutex_lock(&g_init_mutex);
    if (!g_curl_initialized) {
        if (curl_global_init(CURL_GLOBAL_DEFAULT) != CURLE_OK) ok = 0;
        else g_curl_initialized = 1;
    }
    if (ok) g_active_requests++;
    pthread_mutex_unlock(&g_init_mutex);
    return ok;
}

static void release_curl_global(void) {
    pthread_mutex_lock(&g_init_mutex);
    if (g_active_requests > 0) g_active_requests--;
    if (g_init_refs == 0 && g_active_requests == 0 && g_curl_initialized) {
        curl_global_cleanup();
        g_curl_initialized = 0;
    }
    pthread_mutex_unlock(&g_init_mutex);
}

/**
 * @brief Allocates a NUL-terminated copy of @p n bytes from @p src.
 *
 * @param src Source bytes to copy; may be NULL if @p n is 0.
 * @param n Number of bytes to copy from @p src.
 * @return Newly allocated, NUL-terminated buffer of @p n + 1 bytes, or NULL on OOM.
 */
static char* checked_strdup_n(const char* src, size_t n) {
    if (n == SIZE_MAX) return NULL;
    char* out = (char*)malloc(n + 1);
    if (!out) return NULL;
    if (n > 0 && src) memcpy(out, src, n);
    out[n] = '\0';
    return out;
}

/* Body accumulator. libcurl calls write_cb in chunks; we grow the
 * buffer geometrically to keep amortized cost O(n). */
typedef struct {
    char*  data;
    size_t len;
    size_t cap;
} body_buf_t;

/**
 * @brief libcurl write callback that appends received bytes into a body_buf_t.
 *
 * Grows @p userdata's buffer geometrically (doubling) so repeated
 * chunked writes stay amortized O(n), and keeps the buffer
 * NUL-terminated after each append.
 *
 * @param ptr Chunk of received data from libcurl.
 * @param size Element size, per libcurl's CURLOPT_WRITEFUNCTION contract.
 * @param nmemb Element count; total bytes received is @p size * @p nmemb.
 * @param userdata The body_buf_t* accumulator passed via CURLOPT_WRITEDATA.
 * @return Number of bytes consumed; returning 0 (on a realloc failure) signals libcurl to abort the transfer.
 */
static size_t write_cb(void* ptr, size_t size, size_t nmemb, void* userdata) {
    body_buf_t* buf = (body_buf_t*)userdata;
    if (size != 0 && nmemb > SIZE_MAX / size) return 0;
    size_t add = size * nmemb;
    if (buf->len > ESHKOL_HTTP_MAX_RESPONSE_BYTES - add) return 0;
    if (buf->len + add + 1 > buf->cap) {
        size_t new_cap = buf->cap == 0 ? 4096 : buf->cap * 2;
        while (new_cap < buf->len + add + 1) new_cap *= 2;
        char* grown = (char*)realloc(buf->data, new_cap);
        if (!grown) return 0;  /* signals curl to abort */
        buf->data = grown;
        buf->cap = new_cap;
    }
    memcpy(buf->data + buf->len, ptr, add);
    buf->len += add;
    buf->data[buf->len] = '\0';
    return add;
}

static struct curl_slist* header_lines_to_slist(const char* lines, int* ok) {
    struct curl_slist* result = NULL;
    *ok = 1;
    if (!lines || !*lines) return NULL;
    const char* cursor = lines;
    while (*cursor) {
        const char* end = strchr(cursor, '\n');
        size_t length = end ? (size_t)(end - cursor) : strlen(cursor);
        if (length == 0) {
            cursor = end ? end + 1 : cursor + length;
            continue;
        }
        const char* colon = memchr(cursor, ':', length);
        if (!colon) {
            *ok = 0;
            curl_slist_free_all(result);
            return NULL;
        }
        size_t name_length = (size_t)(colon - cursor);
        const char* value = colon + 1;
        size_t value_length = length - name_length - 1;
        while (value_length && *value == ' ') {
            value++;
            value_length--;
        }
        if (!eshkol_http_valid_token(cursor, name_length) ||
            eshkol_http_reserved_field_name(cursor, name_length, 0) ||
            !eshkol_http_valid_field_value(value, value_length)) {
            *ok = 0;
            curl_slist_free_all(result);
            return NULL;
        }
        char* line = checked_strdup_n(cursor, length);
        if (!line) {
            *ok = 0;
            curl_slist_free_all(result);
            return NULL;
        }
        struct curl_slist* grown = curl_slist_append(result, line);
        free(line);
        if (!grown) {
            *ok = 0;
            curl_slist_free_all(result);
            return NULL;
        }
        result = grown;
        cursor = end ? end + 1 : cursor + length;
    }
    return result;
}

static int slist_append_checked(struct curl_slist** list, const char* line) {
    struct curl_slist* grown = curl_slist_append(*list, line);
    if (!grown) return 0;
    *list = grown;
    return 1;
}

/* Configure shared curl options for all requests. Centralizing this
 * means TLS cert verification and redirect policy are consistent
 * across get/post/post_json. */
/**
 * @brief Applies the curl options shared by all HTTP requests (GET/POST/POST-JSON).
 *
 * Wires up the write callback/buffer, enables following redirects (up
 * to 10), disables libcurl's SIGPIPE handling for thread-safety, sets
 * the connect and total timeouts, sets a fixed User-Agent, and enables
 * TLS peer and host verification.
 *
 * @param curl The easy handle to configure.
 * @param buf Body accumulator to receive the response via write_cb().
 * @param timeout_ms Total request timeout in milliseconds; values <= 0 default to 30000ms.
 */
static void apply_common_opts(CURL* curl, body_buf_t* buf, int32_t timeout_ms) {
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, write_cb);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, buf);
    curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 1L);
    curl_easy_setopt(curl, CURLOPT_MAXREDIRS, 10L);
    curl_easy_setopt(curl, CURLOPT_PROTOCOLS_STR, "http,https");
    curl_easy_setopt(curl, CURLOPT_REDIR_PROTOCOLS_STR, "http,https");
    curl_easy_setopt(curl, CURLOPT_NOSIGNAL, 1L);  /* thread-safety: no SIGPIPE handler */
    curl_easy_setopt(curl, CURLOPT_TIMEOUT_MS, (long)(timeout_ms > 0 ? timeout_ms : 30000));
    curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT_MS, 10000L);
    curl_easy_setopt(curl, CURLOPT_USERAGENT, "eshkol-agent/1.2");
    /* TLS verification: ON by default. Callers wanting to talk to
     * self-signed dev servers must do so via subprocess curl until we
     * add an explicit insecure-mode flag. */
    curl_easy_setopt(curl, CURLOPT_SSL_VERIFYPEER, 1L);
    curl_easy_setopt(curl, CURLOPT_SSL_VERIFYHOST, 2L);
}

/**
 * @brief Builds a qllm_http_response_t from a completed curl transfer.
 *
 * On a transfer-level failure (@p rc != CURLE_OK), returns a response
 * with status 0 and an error string from curl_easy_strerror(), and
 * frees the partially-accumulated body. On success, reads the HTTP
 * status code from @p curl and transfers ownership of @p buf's data
 * into the response body, allocating an empty string instead if no
 * body bytes were ever written so callers never see a NULL body.
 *
 * @param curl The completed easy handle (read only for the status code on success).
 * @param buf Body accumulator populated by write_cb(); its buffer ownership transfers to the returned response on success.
 * @param rc The CURLcode result of curl_easy_perform().
 * @return Newly allocated response; never NULL.
 */
static qllm_http_response_t* finalize_response(CURL* curl, body_buf_t* buf, CURLcode rc) {
    qllm_http_response_t* resp = (qllm_http_response_t*)calloc(1, sizeof(*resp));
    if (!resp) {
        free(buf->data);
        return NULL;
    }
    if (rc != CURLE_OK) {
        const char* msg = curl_easy_strerror(rc);
        resp->status = 0;
        resp->error = checked_strdup_n(msg, msg ? strlen(msg) : 0);
        free(buf->data);
    } else {
        long http_status = 0;
        curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &http_status);
        resp->status = (int32_t)http_status;
        /* Always hand back a non-NULL body buffer so callers can do
         * string ops without first nullchecking. Empty body -> "". */
        if (buf->data == NULL) {
            resp->body = checked_strdup_n("", 0);
            if (!resp->body) {
                free(resp);
                return NULL;
            }
            resp->body_len = 0;
        } else {
            resp->body = buf->data;     /* transfer ownership */
            resp->body_len = (int64_t)buf->len;
        }
    }
    return resp;
}

/* ============================================================================
 * Public ABI — qllm_http_*
 * ============================================================================ */

/**
 * @brief Initializes libcurl's global state, ref-counted so concurrent/nested init calls are safe.
 *
 * Only the first call (when the ref count is 0) actually invokes
 * curl_global_init(); subsequent calls just increment the ref count.
 *
 * @return 1 on success, 0 if curl_global_init() failed.
 */
int32_t qllm_http_init(void) {
    pthread_mutex_lock(&g_init_mutex);
    if (!g_curl_initialized) {
        CURLcode rc = curl_global_init(CURL_GLOBAL_DEFAULT);
        if (rc != CURLE_OK) {
            pthread_mutex_unlock(&g_init_mutex);
            return 0;
        }
        g_curl_initialized = 1;
    }
    g_init_refs++;
    pthread_mutex_unlock(&g_init_mutex);
    return 1;
}

/**
 * @brief Decrements the libcurl init ref count, tearing down global state only when it reaches zero.
 *
 * Pairs with qllm_http_init(); safe to call even if the ref count is already 0.
 */
void qllm_http_shutdown(void) {
    pthread_mutex_lock(&g_init_mutex);
    if (g_init_refs > 0) {
        g_init_refs--;
        if (g_init_refs == 0 && g_active_requests == 0 && g_curl_initialized) {
            curl_global_cleanup();
            g_curl_initialized = 0;
        }
    }
    pthread_mutex_unlock(&g_init_mutex);
}

/**
 * @brief Reports whether the linked libcurl build has TLS/SSL support.
 *
 * @return 1 if the CURL_VERSION_SSL feature bit is set, 0 otherwise or if version info is unavailable.
 */
int32_t qllm_http_has_ssl(void) {
    /* libcurl built without TLS would still link; check the feature
     * bitmap to give an accurate answer. */
    if (!acquire_curl_global()) return 0;
    curl_version_info_data* info = curl_version_info(CURLVERSION_NOW);
    int result = info && (info->features & CURL_VERSION_SSL) ? 1 : 0;
    release_curl_global();
    return result;
}

/**
 * @brief Performs a blocking HTTP GET and returns the response.
 *
 * Lazily calls qllm_http_init() if the agent never initialized libcurl
 * explicitly. Each call creates and destroys its own CURL easy handle,
 * so this is safe to call concurrently from multiple threads.
 *
 * @param url Target URL; NULL returns NULL immediately.
 * @param timeout_ms Total request timeout in milliseconds (see apply_common_opts()).
 * @return Newly allocated response (caller must call qllm_http_response_free()), or NULL if @p url is NULL or the easy handle could not be created.
 */
qllm_http_response_t* qllm_http_get(const char* url, int32_t timeout_ms) {
    if (!eshkol_http_valid_absolute_url(url)) return NULL;
    /* Lazy-init: the agent may forget to call http-init before its first
     * request. One-shot init+leak is cheaper than a hard error here. */
    eshkol_capability_enforce("network", "http-request");
    if (!acquire_curl_global()) return NULL;

    CURL* curl = curl_easy_init();
    if (!curl) {
        release_curl_global();
        return NULL;
    }

    body_buf_t buf = {0};
    apply_common_opts(curl, &buf, timeout_ms);
    curl_easy_setopt(curl, CURLOPT_URL, url);
    curl_easy_setopt(curl, CURLOPT_HTTPGET, 1L);

    CURLcode rc = curl_easy_perform(curl);
    qllm_http_response_t* resp = finalize_response(curl, &buf, rc);
    curl_easy_cleanup(curl);
    release_curl_global();
    return resp;
}

/* qllm_http_post takes header strings as a flat "Name: value\0Name: value\0"
 * style array — that's the layout the qLLM C client uses. Eshkol's
 * http.esk currently doesn't pass headers through this path (it goes
 * via http-post-json-raw), but provide the full ABI for forward compat. */
/**
 * @brief Performs a blocking HTTP POST with an optional body and header list.
 *
 * @param url Target URL; NULL returns NULL immediately.
 * @param headers Array of @p header_count "Name: value" header strings; may be NULL.
 * @param header_count Number of entries in @p headers.
 * @param body Request body bytes; ignored if @p body_len <= 0.
 * @param body_len Length of @p body in bytes.
 * @param timeout_ms Total request timeout in milliseconds.
 * @return Newly allocated response (caller must call qllm_http_response_free()), or NULL if @p url is NULL or the easy handle could not be created.
 */
qllm_http_response_t* qllm_http_post(const char* url,
                                     const char** headers,
                                     int64_t header_count,
                                     const char* body,
                                     int64_t body_len,
                                     int32_t timeout_ms) {
    if (!eshkol_http_valid_absolute_url(url) || body_len < 0 ||
        (!body && body_len != 0)) return NULL;
    eshkol_capability_enforce("network", "http-request");
    if (!acquire_curl_global()) return NULL;

    CURL* curl = curl_easy_init();
    if (!curl) {
        release_curl_global();
        return NULL;
    }

    body_buf_t buf = {0};
    apply_common_opts(curl, &buf, timeout_ms);
    curl_easy_setopt(curl, CURLOPT_URL, url);
    curl_easy_setopt(curl, CURLOPT_POST, 1L);
    if (body && body_len > 0) {
        curl_easy_setopt(curl, CURLOPT_POSTFIELDS, body);
        curl_easy_setopt(curl, CURLOPT_POSTFIELDSIZE_LARGE, (curl_off_t)body_len);
    } else {
        curl_easy_setopt(curl, CURLOPT_POSTFIELDSIZE, 0L);
    }

    struct curl_slist* slist = NULL;
    for (int64_t i = 0; i < header_count && headers; i++) {
        if (headers[i] &&
            (!eshkol_http_header_line_admissible(headers[i]) ||
             !slist_append_checked(&slist, headers[i]))) {
            curl_slist_free_all(slist);
            curl_easy_cleanup(curl);
            release_curl_global();
            return NULL;
        }
    }
    if (slist) curl_easy_setopt(curl, CURLOPT_HTTPHEADER, slist);

    CURLcode rc = curl_easy_perform(curl);
    qllm_http_response_t* resp = finalize_response(curl, &buf, rc);
    if (slist) curl_slist_free_all(slist);
    curl_easy_cleanup(curl);
    release_curl_global();
    return resp;
}

/* Convenience wrapper used by Anthropic API calls etc.: POSTs a JSON
 * body with Content-Type application/json plus an optional auth header.
 * The auth_header string is taken verbatim — caller is responsible
 * for choosing "Authorization: Bearer ..." vs "x-api-key: ..." etc. */
/**
 * @brief Performs a blocking HTTP POST of a JSON body with Content-Type/Accept headers, plus an optional auth header.
 *
 * @param url Target URL; NULL returns NULL immediately.
 * @param body JSON request body; its strlen() determines the length sent, empty/NULL sends no body.
 * @param auth_header Full "Header-Name: value" line to add verbatim, or NULL/empty to omit.
 * @param timeout_ms Total request timeout in milliseconds.
 * @return Newly allocated response (caller must call qllm_http_response_free()), or NULL if @p url is NULL or the easy handle could not be created.
 */
qllm_http_response_t* qllm_http_post_json(const char* url,
                                          const char* body,
                                          const char* auth_header,
                                          int32_t timeout_ms) {
    if (!eshkol_http_valid_absolute_url(url)) return NULL;
    eshkol_capability_enforce("network", "http-request");
    if (!acquire_curl_global()) return NULL;

    CURL* curl = curl_easy_init();
    if (!curl) {
        release_curl_global();
        return NULL;
    }

    body_buf_t buf = {0};
    apply_common_opts(curl, &buf, timeout_ms);
    curl_easy_setopt(curl, CURLOPT_URL, url);
    curl_easy_setopt(curl, CURLOPT_POST, 1L);

    size_t blen = body ? strlen(body) : 0;
    if (blen > 0) {
        curl_easy_setopt(curl, CURLOPT_POSTFIELDS, body);
        curl_easy_setopt(curl, CURLOPT_POSTFIELDSIZE_LARGE, (curl_off_t)blen);
    } else {
        curl_easy_setopt(curl, CURLOPT_POSTFIELDSIZE, 0L);
    }

    struct curl_slist* slist = NULL;
    if (!slist_append_checked(&slist, "Content-Type: application/json") ||
        !slist_append_checked(&slist, "Accept: application/json")) goto post_json_oom;
    /* The agent's http-safe-string check already rejects CRLF/NUL/etc.,
     * so it's safe to inject auth_header verbatim into the slist. We
     * still skip empty/NULL to avoid sending a blank header line. */
    if (auth_header && auth_header[0] != '\0') {
        if (!eshkol_http_header_line_admissible(auth_header) ||
            !slist_append_checked(&slist, auth_header)) goto post_json_oom;
    }
    curl_easy_setopt(curl, CURLOPT_HTTPHEADER, slist);

    CURLcode rc = curl_easy_perform(curl);
    qllm_http_response_t* resp = finalize_response(curl, &buf, rc);
    curl_slist_free_all(slist);
    curl_easy_cleanup(curl);
    release_curl_global();
    return resp;

post_json_oom:
    curl_slist_free_all(slist);
    curl_easy_cleanup(curl);
    release_curl_global();
    return NULL;
}

qllm_http_response_t* eshkol_http_request(const char* method,
                                          const char* url,
                                          const char* header_lines,
                                          const char* body,
                                          int32_t timeout_ms) {
    return eshkol_http_request_bytes(method, url, header_lines, body,
                                     body ? (int64_t)strlen(body) : 0,
                                     timeout_ms);
}

qllm_http_response_t* eshkol_http_request_bytes(const char* method,
                                                const char* url,
                                                const char* header_lines,
                                                const char* body,
                                                int64_t body_len,
                                                int32_t timeout_ms) {
    if (!eshkol_http_valid_method(method) ||
        !eshkol_http_valid_absolute_url(url) || body_len < 0 ||
        (!body && body_len != 0)) return NULL;
    eshkol_capability_enforce("network", "http-request");
    if (!acquire_curl_global()) return NULL;

    CURL* curl = curl_easy_init();
    if (!curl) {
        release_curl_global();
        return NULL;
    }
    body_buf_t response = {0};
    apply_common_opts(curl, &response, timeout_ms);
    curl_easy_setopt(curl, CURLOPT_URL, url);
    if (strcmp(method, "GET") == 0) {
        curl_easy_setopt(curl, CURLOPT_HTTPGET, 1L);
    } else if (strcmp(method, "HEAD") == 0) {
        curl_easy_setopt(curl, CURLOPT_NOBODY, 1L);
    } else {
        curl_easy_setopt(curl, CURLOPT_CUSTOMREQUEST, method);
        curl_easy_setopt(curl, CURLOPT_POSTFIELDS, body ? body : "");
        curl_easy_setopt(curl, CURLOPT_POSTFIELDSIZE_LARGE, (curl_off_t)body_len);
    }

    int headers_ok = 0;
    struct curl_slist* headers = header_lines_to_slist(header_lines, &headers_ok);
    if (!headers_ok) {
        curl_easy_cleanup(curl);
        release_curl_global();
        return NULL;
    }
    if (headers) curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);
    CURLcode rc = curl_easy_perform(curl);
    qllm_http_response_t* result = finalize_response(curl, &response, rc);
    curl_slist_free_all(headers);
    curl_easy_cleanup(curl);
    release_curl_global();
    return result;
}

/**
 * @brief Returns the HTTP status code of a response.
 *
 * @param resp Response to inspect; NULL is safe.
 * @return The HTTP status code, or 0 if @p resp is NULL or the transfer failed before a response was received.
 */
int32_t qllm_http_response_status(qllm_http_response_t* resp) {
    return resp ? resp->status : 0;
}

/**
 * @brief Returns the response body as a NUL-terminated string.
 *
 * @param resp Response to inspect; NULL is safe.
 * @return Pointer to the NUL-terminated body (owned by @p resp), or NULL if @p resp is NULL.
 */
const char* qllm_http_response_body(qllm_http_response_t* resp) {
    return resp ? resp->body : NULL;
}

/**
 * @brief Returns the response body length in bytes (binary-safe, excludes the NUL terminator).
 *
 * @param resp Response to inspect; NULL is safe.
 * @return Body length in bytes, or 0 if @p resp is NULL.
 */
int64_t qllm_http_response_body_len(qllm_http_response_t* resp) {
    return resp ? resp->body_len : 0;
}

const char* qllm_http_response_error(qllm_http_response_t* resp) {
    return resp ? resp->error : NULL;
}

/**
 * @brief Frees a response and its owned body/error strings.
 *
 * @param resp Response to free; NULL is a no-op.
 */
void qllm_http_response_free(qllm_http_response_t* resp) {
    if (!resp) return;
    free(resp->body);
    free(resp->error);
    free(resp);
}

/**
 * @brief Maps a curl error code to a human-readable string.
 *
 * @param code A CURLcode value; codes <= 0 are treated as "no error".
 * @return A static, non-owned string describing the error.
 */
const char* qllm_http_error_string(int32_t code) {
    /* Map curl error codes to human strings. Negative or zero → no error. */
    if (code <= 0) return "no error";
    return curl_easy_strerror((CURLcode)code);
}

typedef struct eshkol_curl_stream {
    CURLM* multi;
    CURL* easy;
    struct curl_slist* headers;
    eshkol_sse_parser_t* parser;
    int running;
    int done;
    int global_acquired;
    int headers_complete;
    int established;
    long status;
    CURLcode result;
    char error[CURL_ERROR_SIZE];
} eshkol_curl_stream_t;

static size_t stream_header_cb(char* buffer, size_t size, size_t nmemb,
                               void* userdata) {
    eshkol_curl_stream_t* stream = (eshkol_curl_stream_t*)userdata;
    if (size != 0 && nmemb > SIZE_MAX / size) return 0;
    size_t count = size * nmemb;
    if (count >= 5 && memcmp(buffer, "HTTP/", 5) == 0) {
        const char* end_buf = buffer + count;
        const char* space = (const char*)memchr(buffer, ' ', count);
        if (space) {
            const char* p = space + 1;
            while (p < end_buf && *p == ' ') p++;
            if (end_buf - p >= 3 &&
                p[0] >= '0' && p[0] <= '9' &&
                p[1] >= '0' && p[1] <= '9' &&
                p[2] >= '0' && p[2] <= '9' &&
                (end_buf - p == 3 || p[3] == ' ' || p[3] == '\r' || p[3] == '\n')) {
                long status = (long)(p[0] - '0') * 100 +
                              (long)(p[1] - '0') * 10 +
                              (long)(p[2] - '0');
                if (status >= 100 && status <= 999) {
                    stream->status = status;
                    stream->headers_complete = 0;
                    stream->established = 0;
                }
            }
        }
    } else if ((count == 2 && buffer[0] == '\r' && buffer[1] == '\n') ||
               (count == 1 && buffer[0] == '\n')) {
        stream->headers_complete = 1;
        if (stream->status >= 200 && stream->status < 300)
            stream->established = 1;
    }
    return count;
}

static size_t stream_write_cb(void* ptr, size_t size, size_t nmemb, void* userdata) {
    eshkol_curl_stream_t* stream = (eshkol_curl_stream_t*)userdata;
    if (size != 0 && nmemb > SIZE_MAX / size) return 0;
    size_t count = size * nmemb;
    return eshkol_sse_parser_feed(stream->parser, (const char*)ptr, count) ? count : 0;
}

static int64_t monotonic_ms(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0;
    return (int64_t)ts.tv_sec * 1000 + ts.tv_nsec / 1000000;
}

static void stream_update_completion(eshkol_curl_stream_t* stream) {
    int pending = 0;
    CURLMsg* message;
    while ((message = curl_multi_info_read(stream->multi, &pending)) != NULL) {
        if (message->msg == CURLMSG_DONE && message->easy_handle == stream->easy) {
            stream->result = message->data.result;
            stream->running = 0;
            stream->done = 1;
        }
    }
}

void* eshkol_http_stream_open(const char* method,
                              const char* url,
                              const char* header_lines,
                              const char* body,
                              int32_t timeout_ms) {
    return eshkol_http_stream_open_bytes(method, url, header_lines, body,
                                         body ? (int64_t)strlen(body) : 0,
                                         timeout_ms);
}

void* eshkol_http_stream_open_bytes(const char* method,
                                    const char* url,
                                    const char* header_lines,
                                    const char* body,
                                    int64_t body_len,
                                    int32_t timeout_ms) {
    if (!eshkol_http_valid_method(method) ||
        !eshkol_http_valid_absolute_url(url) || body_len < 0 ||
        (!body && body_len != 0)) return NULL;
    eshkol_capability_enforce("network", "http-request");
    if (!acquire_curl_global()) return NULL;
    eshkol_curl_stream_t* stream = (eshkol_curl_stream_t*)calloc(1, sizeof(*stream));
    if (!stream) {
        release_curl_global();
        return NULL;
    }
    stream->global_acquired = 1;
    stream->result = CURLE_OK;
    stream->parser = eshkol_sse_parser_create();
    stream->multi = curl_multi_init();
    stream->easy = curl_easy_init();
    if (!stream->parser || !stream->multi || !stream->easy) goto failure;

    int headers_ok = 0;
    stream->headers = header_lines_to_slist(header_lines, &headers_ok);
    if (!headers_ok) goto failure;
    if (!slist_append_checked(&stream->headers, "Accept: text/event-stream") ||
        !slist_append_checked(&stream->headers, "Cache-Control: no-cache"))
        goto failure;

    curl_easy_setopt(stream->easy, CURLOPT_URL, url);
    curl_easy_setopt(stream->easy, CURLOPT_WRITEFUNCTION, stream_write_cb);
    curl_easy_setopt(stream->easy, CURLOPT_WRITEDATA, stream);
    curl_easy_setopt(stream->easy, CURLOPT_HEADERFUNCTION, stream_header_cb);
    curl_easy_setopt(stream->easy, CURLOPT_HEADERDATA, stream);
    curl_easy_setopt(stream->easy, CURLOPT_HTTPHEADER, stream->headers);
    curl_easy_setopt(stream->easy, CURLOPT_FOLLOWLOCATION, 1L);
    curl_easy_setopt(stream->easy, CURLOPT_MAXREDIRS, 10L);
    curl_easy_setopt(stream->easy, CURLOPT_PROTOCOLS_STR, "http,https");
    curl_easy_setopt(stream->easy, CURLOPT_REDIR_PROTOCOLS_STR, "http,https");
    curl_easy_setopt(stream->easy, CURLOPT_SUPPRESS_CONNECT_HEADERS, 1L);
    curl_easy_setopt(stream->easy, CURLOPT_NOSIGNAL, 1L);
    curl_easy_setopt(stream->easy, CURLOPT_CONNECTTIMEOUT_MS,
                     (long)(timeout_ms > 0 ? timeout_ms : 10000));
    curl_easy_setopt(stream->easy, CURLOPT_LOW_SPEED_LIMIT, 1L);
    curl_easy_setopt(stream->easy, CURLOPT_LOW_SPEED_TIME, 60L);
    curl_easy_setopt(stream->easy, CURLOPT_USERAGENT, "eshkol-agent/1.3");
    curl_easy_setopt(stream->easy, CURLOPT_SSL_VERIFYPEER, 1L);
    curl_easy_setopt(stream->easy, CURLOPT_SSL_VERIFYHOST, 2L);
    curl_easy_setopt(stream->easy, CURLOPT_TCP_KEEPALIVE, 1L);
    curl_easy_setopt(stream->easy, CURLOPT_ERRORBUFFER, stream->error);
    if (strcmp(method, "GET") == 0) {
        curl_easy_setopt(stream->easy, CURLOPT_HTTPGET, 1L);
    } else {
        curl_easy_setopt(stream->easy, CURLOPT_CUSTOMREQUEST, method);
        curl_easy_setopt(stream->easy, CURLOPT_POSTFIELDS, body ? body : "");
        curl_easy_setopt(stream->easy, CURLOPT_POSTFIELDSIZE_LARGE,
                         (curl_off_t)body_len);
    }
    if (curl_multi_add_handle(stream->multi, stream->easy) != CURLM_OK) goto failure;
    stream->running = 1;
    int64_t deadline = monotonic_ms() +
                       (timeout_ms > 0 ? timeout_ms : 30000);
    while (!stream->established && !stream->done) {
        CURLMcode multi_rc = curl_multi_perform(stream->multi, &stream->running);
        if (multi_rc != CURLM_OK) {
            snprintf(stream->error, sizeof(stream->error), "%s",
                     curl_multi_strerror(multi_rc));
            stream->done = 1;
            break;
        }
        stream_update_completion(stream);
        if (stream->established || stream->done) break;
        int64_t remaining = deadline - monotonic_ms();
        if (remaining <= 0) {
            snprintf(stream->error, sizeof(stream->error),
                     "SSE response headers timed out");
            stream->done = 1;
            break;
        }
        int ready = 0;
        multi_rc = curl_multi_poll(stream->multi, NULL, 0,
                                   remaining > 1000 ? 1000 : (int)remaining,
                                   &ready);
        if (multi_rc != CURLM_OK) {
            snprintf(stream->error, sizeof(stream->error), "%s",
                     curl_multi_strerror(multi_rc));
            stream->done = 1;
            break;
        }
    }
    if (!stream->established) {
        if (!stream->error[0]) {
            if (stream->status)
                snprintf(stream->error, sizeof(stream->error),
                         "SSE endpoint returned HTTP %ld", stream->status);
            else if (stream->result != CURLE_OK)
                snprintf(stream->error, sizeof(stream->error), "%s",
                         curl_easy_strerror(stream->result));
            else
                snprintf(stream->error, sizeof(stream->error),
                         "SSE connection ended before response headers");
        }
        goto failure;
    }
    return stream;

failure:
    eshkol_http_stream_close(stream);
    return NULL;
}

eshkol_sse_event_t* eshkol_http_stream_next(void* opaque, int32_t timeout_ms) {
    eshkol_curl_stream_t* stream = (eshkol_curl_stream_t*)opaque;
    if (!stream) return NULL;
    eshkol_sse_event_t* event = eshkol_sse_parser_next(stream->parser);
    if (event) return event;
    if (eshkol_sse_parser_failed(stream->parser)) {
        snprintf(stream->error, sizeof(stream->error),
                 "Invalid or oversized SSE event stream");
        stream->done = 1;
        return NULL;
    }
    int64_t deadline = monotonic_ms() + (timeout_ms > 0 ? timeout_ms : 30000);
    while (!stream->done) {
        CURLMcode multi_rc = curl_multi_perform(stream->multi, &stream->running);
        if (multi_rc != CURLM_OK) {
            snprintf(stream->error, sizeof(stream->error), "%s",
                     curl_multi_strerror(multi_rc));
            stream->done = 1;
            break;
        }
        stream_update_completion(stream);
        event = eshkol_sse_parser_next(stream->parser);
        if (event) return event;
        if (eshkol_sse_parser_failed(stream->parser)) {
            snprintf(stream->error, sizeof(stream->error),
                     "Invalid or oversized SSE event stream");
            stream->done = 1;
            break;
        }
        if (stream->done) break;
        int64_t remaining = deadline - monotonic_ms();
        if (remaining <= 0) return NULL;
        int ready = 0;
        multi_rc = curl_multi_poll(stream->multi, NULL, 0,
                                   remaining > 1000 ? 1000 : (int)remaining,
                                   &ready);
        if (multi_rc != CURLM_OK) {
            snprintf(stream->error, sizeof(stream->error), "%s",
                     curl_multi_strerror(multi_rc));
            stream->done = 1;
            break;
        }
    }
    return eshkol_sse_parser_next(stream->parser);
}

int32_t eshkol_http_stream_done(void* opaque) {
    eshkol_curl_stream_t* stream = (eshkol_curl_stream_t*)opaque;
    if (!stream) return 1;
    return stream->done && !eshkol_sse_parser_has_complete_event(stream->parser);
}

const char* eshkol_http_stream_error(void* opaque) {
    eshkol_curl_stream_t* stream = (eshkol_curl_stream_t*)opaque;
    if (!stream) return "invalid stream";
    if (stream->error[0]) return stream->error;
    if (stream->done && stream->result != CURLE_OK)
        return curl_easy_strerror(stream->result);
    return NULL;
}

void eshkol_http_stream_close(void* opaque) {
    eshkol_curl_stream_t* stream = (eshkol_curl_stream_t*)opaque;
    if (!stream) return;
    if (stream->multi && stream->easy) curl_multi_remove_handle(stream->multi, stream->easy);
    if (stream->easy) curl_easy_cleanup(stream->easy);
    if (stream->multi) curl_multi_cleanup(stream->multi);
    curl_slist_free_all(stream->headers);
    eshkol_sse_parser_destroy(stream->parser);
    if (stream->global_acquired) release_curl_global();
    free(stream);
}

#endif /* ESHKOL_HAVE_LIBCURL */
