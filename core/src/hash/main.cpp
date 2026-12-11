#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

extern "C" {
#include "hash/sha256/sha256.h"
#include "hash/xxhash/xxhash.h"
}

#include "hash/sha1/sha1.h"

using vendor_hash::SHA1_CTX;
using vendor_hash::SHA1Final;
using vendor_hash::SHA1Init;
using vendor_hash::SHA1Update;

#define PFCL_HASH_VERSION "0.1.0"

namespace {

enum class format_type {
    pretty,
    json,
};

enum class verification_status {
    not_found,
    mismatch,
    ok,
};

enum exit_code {
    EXIT_HASH_SUCCESS = 0,
    EXIT_HASH_FAILURE = 1,
    EXIT_HASH_MISMATCH = 2,
    EXIT_HASH_MANIFEST_MISSING_ENTRY = 3,
    EXIT_HASH_MANIFEST_UNKNOWN_HASH = 4,
    EXIT_HASH_MANIFEST_FILE_ERROR = 5,
    EXIT_HASH_CLI = 6,
};

struct options {
    std::string input;
    std::string outfile;
    std::string manifest_file;
    bool format_explicit = false;
    format_type format = format_type::pretty;
    bool xxh64 = false;
    bool sha1 = false;
    bool sha256 = false;
    bool uuid = false;
    bool no_layer = false;
};

struct manifest_options {
    bool xxh64 = false;
    bool sha1 = false;
    bool sha256 = false;
    bool uuid = false;
};

struct hash_record {
    const char * algorithm;
    const char * scope;
    std::string name;
    std::string target;
    std::string digest;
    bool checked = false;
    verification_status verification = verification_status::not_found;
};

struct hash_report {
    std::string input;
    std::string manifest_file;
    std::vector<hash_record> records;
    int exit_code = EXIT_HASH_SUCCESS;
    const char * verification_result = "not_requested";
};

void print_help(FILE * stream) {
    std::fprintf(stream,
        "Usage: pfcl-hash MODEL [OPTIONS]\n"
        "\n"
        "Generate or verify GGUF tensor payload hashes.\n"
        "\n"
        "Options:\n"
        "  -h, --help         Show this help and exit\n"
        "  --version          Show the version and exit\n"
        "  --format FORMAT    Output format: pretty or json (default: pretty)\n"
        "  --outfile FILE     Write output to FILE instead of stdout\n"
        "  --xxh64            Use xxh64 hash\n"
        "  --sha1             Use SHA-1 hash\n"
        "  --sha256           Use SHA-256 hash\n"
        "  --all              Use xxh64, SHA-1, and SHA-256\n"
        "  --uuid             Generate UUIDv5 ID\n"
        "  --no-layer         Exclude per-tensor hashes\n"
        "  -c, --check FILE   Verify against a manifest\n"
        "\n"
        "With --outfile, a .json filename selects JSON unless --format is explicit.\n");
}

bool ends_with(const std::string & value, const char * suffix) {
    const std::size_t suffix_length = std::strlen(suffix);
    return value.size() >= suffix_length &&
           value.compare(value.size() - suffix_length, suffix_length, suffix) == 0;
}

int parse_options(int argc, char ** argv, options & values) {
    for (int index = 1; index < argc; ++index) {
        const std::string argument = argv[index];
        if (argument == "-h" || argument == "--help") {
            return 1;
        }
        if (argument == "--version") {
            return 2;
        }
        if (argument == "--format") {
            if (++index >= argc) {
                std::fprintf(stderr, "pfcl-hash: --format requires json or pretty\n");
                return -1;
            }
            const std::string format = argv[index];
            if (format == "json") {
                values.format = format_type::json;
            } else if (format == "pretty") {
                values.format = format_type::pretty;
            } else {
                std::fprintf(stderr, "pfcl-hash: unknown format '%s'\n", argv[index]);
                return -1;
            }
            values.format_explicit = true;
        } else if (argument == "--outfile") {
            if (++index >= argc) {
                std::fprintf(stderr, "pfcl-hash: --outfile requires a file path\n");
                return -1;
            }
            values.outfile = argv[index];
        } else if (argument == "--xxh64") {
            values.xxh64 = true;
        } else if (argument == "--sha1") {
            values.sha1 = true;
        } else if (argument == "--sha256") {
            values.sha256 = true;
        } else if (argument == "--all") {
            values.xxh64 = true;
            values.sha1 = true;
            values.sha256 = true;
        } else if (argument == "--uuid") {
            values.uuid = true;
        } else if (argument == "--no-layer") {
            values.no_layer = true;
        } else if (argument == "-c" || argument == "--check") {
            if (++index >= argc) {
                std::fprintf(stderr, "pfcl-hash: %s requires a manifest path\n", argument.c_str());
                return -1;
            }
            values.manifest_file = argv[index];
        } else if (argument.compare(0, 2, "--") == 0) {
            std::fprintf(stderr, "pfcl-hash: unknown option '%s'\n", argument.c_str());
            return -1;
        } else if (values.input.empty()) {
            values.input = argument;
        } else {
            std::fprintf(stderr, "pfcl-hash: unexpected argument '%s'\n", argument.c_str());
            return -1;
        }
    }
    if (values.input.empty()) {
        std::fprintf(stderr, "pfcl-hash: a GGUF model path is required\nTry 'pfcl-hash --help'.\n");
        return -1;
    }
    if (!values.format_explicit && !values.outfile.empty() && ends_with(values.outfile, ".json")) {
        values.format = format_type::json;
    }
    return 0;
}

bool load_manifest_types(const std::string & path, manifest_options & result) {
    std::ifstream file(path);
    if (!file.is_open()) {
        return false;
    }
    std::string line;
    while (std::getline(file, line)) {
        std::istringstream stream(line);
        std::string algorithm;
        if (!(stream >> algorithm)) {
            continue;
        }
        if (algorithm == "sha256") result.sha256 = true;
        else if (algorithm == "sha1") result.sha1 = true;
        else if (algorithm == "xxh64") result.xxh64 = true;
        else if (algorithm == "uuid") result.uuid = true;
    }
    return true;
}

verification_status verify_manifest(const std::string & path, const hash_record & record) {
    if (path.empty()) {
        return verification_status::not_found;
    }
    std::ifstream file(path);
    if (!file.is_open()) {
        return verification_status::not_found;
    }
    std::string line;
    while (std::getline(file, line)) {
        std::istringstream stream(line);
        std::string algorithm;
        std::string digest;
        std::string target;
        if (stream >> algorithm >> digest >> target &&
            algorithm == record.algorithm && target == record.target) {
            return digest == record.digest ? verification_status::ok : verification_status::mismatch;
        }
    }
    return verification_status::not_found;
}

std::string bytes_to_hex(const unsigned char * bytes, std::size_t count) {
    static const char digits[] = "0123456789abcdef";
    std::string result(count * 2, '0');
    for (std::size_t index = 0; index < count; ++index) {
        result[index * 2] = digits[bytes[index] >> 4];
        result[index * 2 + 1] = digits[bytes[index] & 0x0f];
    }
    return result;
}

std::string xxh64_to_hex(XXH64_hash_t value) {
    std::string result(16, '0');
    for (int index = 0; index < 8; ++index) {
        const unsigned char byte = static_cast<unsigned char>(value >> (8 * (7 - index)));
        static const char digits[] = "0123456789abcdef";
        result[index * 2] = digits[byte >> 4];
        result[index * 2 + 1] = digits[byte & 0x0f];
    }
    return result;
}

void sha1_update(SHA1_CTX & context, const unsigned char * data, std::size_t size) {
    const std::size_t chunk_limit = std::numeric_limits<std::uint32_t>::max();
    while (size > 0) {
        const std::size_t chunk = std::min(size, chunk_limit);
        SHA1Update(&context, data, static_cast<std::uint32_t>(chunk));
        data += chunk;
        size -= chunk;
    }
}

std::string sha1_hex(const void * data, std::size_t size) {
    SHA1_CTX context;
    SHA1Init(&context);
    sha1_update(context, static_cast<const unsigned char *>(data), size);
    unsigned char digest[20];
    SHA1Final(digest, &context);
    return bytes_to_hex(digest, sizeof(digest));
}

std::string sha256_hex(const void * data, std::size_t size) {
    unsigned char digest[SHA256_DIGEST_SIZE];
    sha256_hash(digest, static_cast<const unsigned char *>(data), size);
    return bytes_to_hex(digest, sizeof(digest));
}

hash_record make_record(const options & values, const char * algorithm, const char * name,
                        const std::string & digest) {
    hash_record record;
    record.algorithm = algorithm;
    record.scope = std::strcmp(name, values.input.c_str()) == 0 ? "model" : "tensor";
    record.name = name;
    record.target = name;
    record.digest = digest;
    return record;
}

void verify_record(const options & values, hash_report & report, hash_record & record,
                   bool & model_found, bool & model_mismatch,
                   bool & tensor_found, bool & tensor_mismatch) {
    if (values.manifest_file.empty()) {
        report.records.push_back(std::move(record));
        return;
    }
    record.checked = true;
    record.verification = verify_manifest(values.manifest_file, record);
    const bool is_model = std::strcmp(record.scope, "model") == 0;
    if (record.verification != verification_status::not_found) {
        if (is_model) model_found = true;
        else tensor_found = true;
    }
    if (record.verification == verification_status::mismatch) {
        if (is_model) model_mismatch = true;
        else tensor_mismatch = true;
    }
    report.records.push_back(std::move(record));
}

int generate_report(const options & values, hash_report & report) {
    report.input = values.input;
    report.manifest_file = values.manifest_file;

    struct ggml_context * data_context = nullptr;
    struct gguf_init_params init = {
        false,
        &data_context,
    };
    struct gguf_context * gguf = gguf_init_from_file(values.input.c_str(), init);
    if (gguf == nullptr || data_context == nullptr) {
        std::fprintf(stderr, "pfcl-hash: cannot open GGUF file '%s'\n", values.input.c_str());
        gguf_free(gguf);
        ggml_free(data_context);
        return EXIT_HASH_MANIFEST_FILE_ERROR;
    }

    XXH64_state_t * xxh64_context = nullptr;
    if (values.xxh64) {
        xxh64_context = XXH64_createState();
        if (xxh64_context == nullptr || XXH64_reset(xxh64_context, 0) == XXH_ERROR) {
            std::fprintf(stderr, "pfcl-hash: failed to initialize xxh64\n");
            XXH64_freeState(xxh64_context);
            gguf_free(gguf);
            ggml_free(data_context);
            return EXIT_HASH_FAILURE;
        }
    }

    SHA1_CTX sha1_context;
    sha256_t sha256_context;
    SHA1_CTX uuid_context;
    if (values.sha1) SHA1Init(&sha1_context);
    if (values.sha256) sha256_init(&sha256_context);
    if (values.uuid) {
        static const unsigned char namespace_bytes[] = {
            0xef, 0x00, 0x12, 0x06, 0xda, 0xdc, 0x5f, 0x6d,
            0xa1, 0x5f, 0x33, 0x59, 0xe5, 0x77, 0xd4, 0xe5,
        };
        SHA1Init(&uuid_context);
        SHA1Update(&uuid_context, namespace_bytes, sizeof(namespace_bytes));
    }

    bool model_found = false;
    bool model_mismatch = false;
    bool tensor_found = false;
    bool tensor_mismatch = false;

    const std::int64_t tensor_count = gguf_get_n_tensors(gguf);
    for (std::int64_t index = 0; index < tensor_count; ++index) {
        const char * name = gguf_get_tensor_name(gguf, static_cast<int>(index));
        struct ggml_tensor * tensor = ggml_get_tensor(data_context, name);
        if (tensor == nullptr) {
            std::fprintf(stderr, "pfcl-hash: tensor '%s' is unavailable\n", name);
            XXH64_freeState(xxh64_context);
            gguf_free(gguf);
            ggml_free(data_context);
            return EXIT_HASH_FAILURE;
        }
        const unsigned char * data = static_cast<const unsigned char *>(tensor->data);
        const std::size_t size = ggml_nbytes(tensor);
        const std::string tensor_target = values.input + ":" + name;

        if (values.xxh64) {
            if (!values.no_layer) {
                auto record = make_record(values, "xxh64", tensor_target.c_str(), xxh64_to_hex(XXH64(data, size, 0)));
                record.name = name;
                verify_record(values, report, record, model_found, model_mismatch, tensor_found, tensor_mismatch);
            }
            if (XXH64_update(xxh64_context, data, size) == XXH_ERROR) {
                std::fprintf(stderr, "pfcl-hash: failed while computing xxh64\n");
                XXH64_freeState(xxh64_context);
                gguf_free(gguf);
                ggml_free(data_context);
                return EXIT_HASH_FAILURE;
            }
        }
        if (values.sha1) {
            if (!values.no_layer) {
                auto record = make_record(values, "sha1", tensor_target.c_str(), sha1_hex(data, size));
                record.name = name;
                verify_record(values, report, record, model_found, model_mismatch, tensor_found, tensor_mismatch);
            }
            sha1_update(sha1_context, data, size);
        }
        if (values.sha256) {
            if (!values.no_layer) {
                auto record = make_record(values, "sha256", tensor_target.c_str(), sha256_hex(data, size));
                record.name = name;
                verify_record(values, report, record, model_found, model_mismatch, tensor_found, tensor_mismatch);
            }
            sha256_update(&sha256_context, data, size);
        }
        if (values.uuid) {
            sha1_update(uuid_context, data, size);
        }
    }

    if (values.xxh64) {
        auto record = make_record(values, "xxh64", values.input.c_str(), xxh64_to_hex(XXH64_digest(xxh64_context)));
        verify_record(values, report, record, model_found, model_mismatch, tensor_found, tensor_mismatch);
        XXH64_freeState(xxh64_context);
    }
    if (values.sha1) {
        unsigned char digest[20];
        SHA1Final(digest, &sha1_context);
        auto record = make_record(values, "sha1", values.input.c_str(), bytes_to_hex(digest, sizeof(digest)));
        verify_record(values, report, record, model_found, model_mismatch, tensor_found, tensor_mismatch);
    }
    if (values.sha256) {
        unsigned char digest[SHA256_DIGEST_SIZE];
        sha256_final(&sha256_context, digest);
        auto record = make_record(values, "sha256", values.input.c_str(), bytes_to_hex(digest, sizeof(digest)));
        verify_record(values, report, record, model_found, model_mismatch, tensor_found, tensor_mismatch);
    }
    if (values.uuid) {
        unsigned char digest[20];
        SHA1Final(digest, &uuid_context);
        unsigned char uuid[16];
        std::memcpy(uuid, digest, sizeof(uuid));
        uuid[6] = static_cast<unsigned char>((uuid[6] & 0x0f) | 0x50);
        uuid[8] = static_cast<unsigned char>((uuid[8] & 0x3f) | 0x80);
        char text[37];
        std::snprintf(text, sizeof(text),
            "%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x",
            uuid[0], uuid[1], uuid[2], uuid[3], uuid[4], uuid[5], uuid[6], uuid[7],
            uuid[8], uuid[9], uuid[10], uuid[11], uuid[12], uuid[13], uuid[14], uuid[15]);
        auto record = make_record(values, "uuid", values.input.c_str(), text);
        verify_record(values, report, record, model_found, model_mismatch, tensor_found, tensor_mismatch);
    }

    gguf_free(gguf);
    ggml_free(data_context);

    if (!values.manifest_file.empty()) {
        if (!model_found && !tensor_found) {
            report.exit_code = EXIT_HASH_MANIFEST_MISSING_ENTRY;
            report.verification_result = "manifest_missing_entry";
        } else if (model_mismatch || tensor_mismatch) {
            report.exit_code = EXIT_HASH_FAILURE;
            report.verification_result = "mismatch";
        } else {
            report.verification_result = "success";
        }
    }
    return EXIT_HASH_SUCCESS;
}

const char * verification_name(verification_status status) {
    switch (status) {
        case verification_status::not_found: return "not_found";
        case verification_status::mismatch: return "mismatch";
        case verification_status::ok: return "ok";
    }
    return "unknown";
}

const char * pretty_verification_name(verification_status status) {
    switch (status) {
        case verification_status::not_found: return "Not Found";
        case verification_status::mismatch: return "Mismatch";
        case verification_status::ok: return "Ok";
    }
    return "?";
}

int write_pretty(FILE * stream, const hash_report & report) {
    for (const hash_record & record : report.records) {
        if (std::fprintf(stream, "%-8s  %-s  %s", record.algorithm, record.digest.c_str(),
                         record.target.c_str()) < 0) return -1;
        if (record.checked &&
            std::fprintf(stream, "  -  %s", pretty_verification_name(record.verification)) < 0) return -1;
        if (std::fputc('\n', stream) == EOF) return -1;
    }
    if (!report.manifest_file.empty() &&
        std::fprintf(stream, "\nVerification results for %s - %s\n", report.manifest_file.c_str(),
                     report.verification_result) < 0) return -1;
    return 0;
}

int json_string(FILE * stream, const std::string & value) {
    if (std::fputc('"', stream) == EOF) return -1;
    for (const unsigned char byte : value) {
        switch (byte) {
            case '"': if (std::fputs("\\\"", stream) == EOF) return -1; break;
            case '\\': if (std::fputs("\\\\", stream) == EOF) return -1; break;
            case '\b': if (std::fputs("\\b", stream) == EOF) return -1; break;
            case '\f': if (std::fputs("\\f", stream) == EOF) return -1; break;
            case '\n': if (std::fputs("\\n", stream) == EOF) return -1; break;
            case '\r': if (std::fputs("\\r", stream) == EOF) return -1; break;
            case '\t': if (std::fputs("\\t", stream) == EOF) return -1; break;
            default:
                if (byte < 0x20) {
                    if (std::fprintf(stream, "\\u%04x", static_cast<unsigned>(byte)) < 0) return -1;
                } else if (std::fputc(byte, stream) == EOF) {
                    return -1;
                }
        }
    }
    return std::fputc('"', stream) == EOF ? -1 : 0;
}

int write_json(FILE * stream, const hash_report & report) {
    if (std::fputs("{\n  \"schema_version\": \"1.0\",\n  \"file\": ", stream) == EOF ||
        json_string(stream, report.input) != 0 ||
        std::fputs(",\n  \"manifest\": ", stream) == EOF) return -1;
    if (report.manifest_file.empty()) {
        if (std::fputs("null", stream) == EOF) return -1;
    } else if (json_string(stream, report.manifest_file) != 0) {
        return -1;
    }
    if (std::fputs(",\n  \"hashes\": [", stream) == EOF) return -1;
    for (std::size_t index = 0; index < report.records.size(); ++index) {
        const hash_record & record = report.records[index];
        if (std::fprintf(stream, "%s\n    {\n      \"algorithm\": ", index == 0 ? "" : ",") < 0 ||
            json_string(stream, record.algorithm) != 0 ||
            std::fputs(",\n      \"scope\": ", stream) == EOF ||
            json_string(stream, record.scope) != 0 ||
            std::fputs(",\n      \"name\": ", stream) == EOF ||
            json_string(stream, record.name) != 0 ||
            std::fputs(",\n      \"digest\": ", stream) == EOF ||
            json_string(stream, record.digest) != 0 ||
            std::fputs(",\n      \"verification\": ", stream) == EOF) return -1;
        if (record.checked) {
            if (json_string(stream, verification_name(record.verification)) != 0) return -1;
        } else if (std::fputs("null", stream) == EOF) {
            return -1;
        }
        if (std::fputs("\n    }", stream) == EOF) return -1;
    }
    if (!report.records.empty() && std::fputs("\n  ", stream) == EOF) return -1;
    if (std::fputs("],\n  \"verification_result\": ", stream) == EOF ||
        json_string(stream, report.verification_result) != 0 ||
        std::fprintf(stream, ",\n  \"exit_code\": %d\n}\n", report.exit_code) < 0) return -1;
    return 0;
}

} // namespace

int main(int argc, char ** argv) {
    options values;
    const int parse_result = parse_options(argc, argv, values);
    if (parse_result == 1) {
        print_help(stdout);
        return EXIT_HASH_SUCCESS;
    }
    if (parse_result == 2) {
        std::printf("pfcl-hash %s\n", PFCL_HASH_VERSION);
        return EXIT_HASH_SUCCESS;
    }
    if (parse_result < 0) {
        return EXIT_HASH_CLI;
    }

    manifest_options manifest;
    if (!values.manifest_file.empty()) {
        if (!load_manifest_types(values.manifest_file, manifest)) {
            std::fprintf(stderr, "pfcl-hash: cannot open manifest '%s'\n", values.manifest_file.c_str());
            return EXIT_HASH_MANIFEST_FILE_ERROR;
        }
        if (!manifest.sha256 && !manifest.sha1 && !manifest.xxh64 && !manifest.uuid) {
            std::fprintf(stderr, "pfcl-hash: manifest has no known hash format\n");
            return EXIT_HASH_MANIFEST_UNKNOWN_HASH;
        }
        if (!values.xxh64 && !values.sha1 && !values.sha256 && !values.uuid) {
            if (manifest.sha256) values.sha256 = true;
            else if (manifest.sha1) values.sha1 = true;
            else if (manifest.xxh64) values.xxh64 = true;
            else values.uuid = true;
        }
    }
    if (!values.xxh64 && !values.sha1 && !values.sha256 && !values.uuid) {
        values.xxh64 = true;
    }

    hash_report report;
    const int generate_result = generate_report(values, report);
    if (generate_result != EXIT_HASH_SUCCESS) {
        return generate_result;
    }

    FILE * output = stdout;
    if (!values.outfile.empty()) {
        output = std::fopen(values.outfile.c_str(), "wb");
        if (output == nullptr) {
            std::fprintf(stderr, "pfcl-hash: cannot open output '%s': %s\n",
                         values.outfile.c_str(), std::strerror(errno));
            return EXIT_HASH_MANIFEST_FILE_ERROR;
        }
    }
    const int write_result = values.format == format_type::json ?
                             write_json(output, report) : write_pretty(output, report);
    const int close_result = output == stdout ? 0 : std::fclose(output);
    if (write_result != 0 || close_result != 0 || (output == stdout && std::fflush(stdout) != 0)) {
        std::fprintf(stderr, "pfcl-hash: failed while writing output\n");
        return EXIT_HASH_MANIFEST_FILE_ERROR;
    }
    return report.exit_code;
}
