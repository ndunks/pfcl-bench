if(NOT DEFINED INSPECTOR OR NOT DEFINED INPUT_FILE)
    message(FATAL_ERROR "INSPECTOR and INPUT_FILE are required")
endif()
file(WRITE "${INPUT_FILE}" "not a gguf file")
execute_process(COMMAND "${INSPECTOR}" "${INPUT_FILE}" --format json
    RESULT_VARIABLE status
    OUTPUT_VARIABLE stdout_text
    ERROR_VARIABLE stderr_text)
if(NOT status EQUAL 4)
    message(FATAL_ERROR "expected malformed-file exit code 4, got ${status}")
endif()
if(NOT stderr_text)
    message(FATAL_ERROR "malformed-file error was not written to stderr")
endif()
if(stdout_text)
    message(FATAL_ERROR "malformed-file error unexpectedly wrote stdout")
endif()
