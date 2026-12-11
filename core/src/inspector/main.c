#include "pfcl/inspector.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define PFCL_INSPECT_VERSION "0.1.0"

static void print_help(FILE * stream) {
    fprintf(stream,
        "Usage: pfcl-inspect MODEL [OPTIONS]\n"
        "\n"
        "Inspect GGUF metadata without loading tensor weights.\n"
        "\n"
        "Options:\n"
        "  --help             Show this help and exit\n"
        "  --version          Show the version and exit\n"
        "  --format FORMAT    Output format: pretty or json (default: pretty)\n"
        "  --outfile FILE     Write output to FILE instead of stdout\n"
        "  --tensors          Include per-tensor details\n"
        "  --tokenizer        Include large tokenizer arrays in JSON output\n"
        "  --template         Include complete chat template content\n"
        "  --capabilities     Include static tool/thinking capability clues\n"
        "\n"
        "With --outfile, a .json filename selects JSON unless --format is explicit.\n"
        "Capability output is static; it never claims runtime verification.\n");
}

static bool ends_with(const char * value, const char * suffix) {
    const size_t value_length = strlen(value);
    const size_t suffix_length = strlen(suffix);
    return value_length >= suffix_length &&
           memcmp(value + value_length - suffix_length, suffix, suffix_length) == 0;
}

static int parse_options(int argc, char ** argv, struct pfcl_options * options) {
    for (int index = 1; index < argc; ++index) {
        const char * argument = argv[index];
        if (strcmp(argument, "--help") == 0) {
            return 1;
        }
        if (strcmp(argument, "--version") == 0) {
            return 2;
        }
        if (strcmp(argument, "--format") == 0) {
            if (++index >= argc) {
                fprintf(stderr, "pfcl-inspect: --format requires json or pretty\n");
                return -1;
            }
            if (strcmp(argv[index], "json") == 0) {
                options->format = PFCL_FORMAT_JSON;
            } else if (strcmp(argv[index], "pretty") == 0) {
                options->format = PFCL_FORMAT_PRETTY;
            } else {
                fprintf(stderr, "pfcl-inspect: unknown format '%s'\n", argv[index]);
                return -1;
            }
            options->format_explicit = true;
        } else if (strcmp(argument, "--outfile") == 0) {
            if (++index >= argc) {
                fprintf(stderr, "pfcl-inspect: --outfile requires a file path\n");
                return -1;
            }
            options->outfile = argv[index];
        } else if (strcmp(argument, "--tensors") == 0) {
            options->tensors = true;
        } else if (strcmp(argument, "--tokenizer") == 0) {
            options->tokenizer = true;
        } else if (strcmp(argument, "--template") == 0) {
            options->chat_template = true;
        } else if (strcmp(argument, "--capabilities") == 0) {
            options->capabilities = true;
        } else if (strncmp(argument, "--", 2) == 0) {
            fprintf(stderr, "pfcl-inspect: unknown option '%s'\n", argument);
            return -1;
        } else if (options->model_path == NULL) {
            options->model_path = argument;
        } else {
            fprintf(stderr, "pfcl-inspect: unexpected argument '%s'\n", argument);
            return -1;
        }
    }
    if (options->model_path == NULL) {
        fprintf(stderr, "pfcl-inspect: a GGUF model path is required\nTry 'pfcl-inspect --help'.\n");
        return -1;
    }
    if (!options->format_explicit && options->outfile != NULL && ends_with(options->outfile, ".json")) {
        options->format = PFCL_FORMAT_JSON;
    }
    return 0;
}

int main(int argc, char ** argv) {
    struct pfcl_options options = {.format = PFCL_FORMAT_PRETTY};
    const int parse_result = parse_options(argc, argv, &options);
    if (parse_result == 1) {
        print_help(stdout);
        return PFCL_EXIT_SUCCESS;
    }
    if (parse_result == 2) {
        printf("pfcl-inspect %s\n", PFCL_INSPECT_VERSION);
        return PFCL_EXIT_SUCCESS;
    }
    if (parse_result < 0) {
        return PFCL_EXIT_CLI;
    }

    struct pfcl_report report = {0};
    const int inspect_result = pfcl_inspect_file(&options, &report);
    if (inspect_result != PFCL_EXIT_SUCCESS) {
        return inspect_result;
    }

    FILE * output = stdout;
    if (options.outfile != NULL) {
        output = fopen(options.outfile, "wb");
        if (output == NULL) {
            fprintf(stderr, "pfcl-inspect: cannot open output '%s': %s\n", options.outfile,
                    strerror(errno));
            pfcl_report_destroy(&report);
            return PFCL_EXIT_FILE;
        }
    }
    const int write_result = pfcl_write_report(output, &report);
    const int close_result = output == stdout ? 0 : fclose(output);
    if (write_result != 0 || close_result != 0 || (output == stdout && fflush(stdout) != 0)) {
        fprintf(stderr, "pfcl-inspect: failed while writing output\n");
        pfcl_report_destroy(&report);
        return PFCL_EXIT_FILE;
    }
    pfcl_report_destroy(&report);
    return PFCL_EXIT_SUCCESS;
}
