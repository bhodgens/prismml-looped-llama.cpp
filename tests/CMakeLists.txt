find_package(Threads REQUIRED)

llama_add_compile_flags()

# Optional args:
# - LINK: libraries to link against (defaults to llama-common, which also brings llama)
function(llama_build source)
    set(options)
    set(oneValueArgs)
    set(multiValueArgs LINK)
    cmake_parse_arguments(LLAMA_BUILD "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    set(TEST_SOURCES ${source} ${LLAMA_BUILD_UNPARSED_ARGUMENTS})

    if (NOT LLAMA_BUILD_LINK)
        set(LLAMA_BUILD_LINK llama-common)
    endif()

    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_TARGET ${LLAMA_TEST_NAME})
    else()
        get_filename_component(TEST_TARGET ${source} NAME_WE)
    endif()

    add_executable(${TEST_TARGET} ${TEST_SOURCES})
    target_compile_features(${TEST_TARGET} PRIVATE cxx_std_17)
    target_link_libraries(${TEST_TARGET} PRIVATE ${LLAMA_BUILD_LINK})
    if (LLAMA_TESTS_INSTALL)
        install(TARGETS ${TEST_TARGET} RUNTIME)
    endif()
endfunction()

function(llama_test target)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_NAME ${LLAMA_TEST_NAME})
    else()
        set(TEST_NAME ${target})
    endif()

    set(TEST_TARGET ${target})

    add_test(
        NAME ${TEST_NAME}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND $<TARGET_FILE:${TEST_TARGET}>
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_NAME} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

function(llama_test_cmd target)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_NAME ${LLAMA_TEST_NAME})
    else()
        set(TEST_NAME ${target})
    endif()

    add_test(
        NAME ${TEST_NAME}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND ${target}
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_NAME} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

# Builds and runs a test source file.
# Optional args:
# - NAME: name of the executable & test target (defaults to the source file name without extension)
# - LABEL: label for the test (defaults to main)
# - ARGS: arguments to pass to the test executable
# - WORKING_DIRECTORY
# - LINK: libraries to link against (defaults to llama-common, which also brings llama)
function(llama_build_and_test source)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS LINK)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    set(TEST_SOURCES ${source} ${LLAMA_TEST_UNPARSED_ARGUMENTS})

    if (NOT LLAMA_TEST_LINK)
        set(LLAMA_TEST_LINK llama-common)
    endif()

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_TARGET ${LLAMA_TEST_NAME})
    else()
        get_filename_component(TEST_TARGET ${source} NAME_WE)
    endif()

    add_executable(${TEST_TARGET} ${TEST_SOURCES})
    target_compile_features(${TEST_TARGET} PRIVATE cxx_std_17)
    if (LLAMA_TESTS_INSTALL)
        install(TARGETS ${TEST_TARGET} RUNTIME)
    endif()
    target_link_libraries(${TEST_TARGET} PRIVATE ${LLAMA_TEST_LINK})

    add_test(
        NAME ${TEST_TARGET}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND $<TARGET_FILE:${TEST_TARGET}>
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_TARGET} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

# build test-tokenizer-0 target once and add many tests
llama_build(test-tokenizer-0.cpp)

llama_test(test-tokenizer-0 NAME test-tokenizer-0-bert-bge        LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-bert-bge.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-command-r       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-command-r.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-deepseek-coder  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-deepseek-coder.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-deepseek-llm    LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-deepseek-llm.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-falcon          LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-falcon.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-gemma-4         LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gemma-4.gguf --check-decode)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-gpt-2           LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-2.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-llama-bpe       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-llama-spm       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-spm.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-mpt             LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-mpt.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-phi-3           LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-phi-3.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-qwen2           LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-qwen2.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-qwen35          LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-qwen35.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-refact          LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-refact.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-starcoder       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-starcoder.gguf)

if (NOT WIN32)
    llama_test_cmd(
        ${CMAKE_CURRENT_SOURCE_DIR}/test-tokenizers-repo.sh
        NAME test-tokenizers-ggml-vocabs
        LABEL behavior
        WORKING_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}
        ARGS https://huggingface.co/ggml-org-dev/vocabs ${PROJECT_SOURCE_DIR}/models/ggml-vocabs
    )
endif()

# dspark Phase 1 forward-graph gate (Tier 1: synthetic tap features / Tier 2:
# diff vs the DeepSpec python reference). Not wired into `ctest` since both
# tiers need a real dspark GGUF passed on the command line; run manually.
# Uses internal functions not exported with LLAMA_API, so like the tests below it
# is skipped on Windows when building with shared libraries.
if (NOT WIN32 OR NOT BUILD_SHARED_LIBS)
    llama_build(test-dspark-forward.cpp)
endif()

# dspark loader gate for the GIDD log-SNR metadata contract: conditioning=true
# requires finite, ordered min/max_log_snr (src/models/dspark.cpp
# load_arch_hparams). Wired into `ctest` but skips (exit 0) until the tiny
# random-weight variant suite is generated into the build tree:
#   python3 tests/gen-tiny-dspark.py --suite <build>/tests/dspark-logsnr-variants
llama_build_and_test(test-dspark-logsnr-meta.cpp LABEL "model"
    ARGS "${CMAKE_CURRENT_BINARY_DIR}/dspark-logsnr-variants")

# Requires a fixture model and reference JSON; run manually.
llama_build(test-dspark-loop.cpp)

# Requires a target/drafter pair; run manually.
llama_build(test-dspark-real-eval.cpp)

if (LLAMA_LLGUIDANCE)
    llama_build_and_test(test-grammar-llguidance.cpp  LABEL "main behavior"  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf)
endif ()

# llama_context state tests: KV and recurrent state save, load, copy, rollback
set(LLAMA_CONTEXT_TEST_SRC
    test-llama-context.cpp
    llama-context/cases-kv.cpp
    llama-context/cases-rs.cpp
    llama-context/test-case.cpp
    llama-context/test-log.cpp
    llama-context/test-runner.cpp
    llama-context/test-util.cpp
)
llama_build(${LLAMA_CONTEXT_TEST_SRC})

if (NOT WIN32 OR NOT BUILD_SHARED_LIBS)
    # these tests are disabled on Windows because they use internal functions not exported with LLAMA_API (when building with shared libraries)
    llama_build_and_test(test-unicode.cpp  LABEL behavior  LINK llama  ARGS ${PROJECT_SOURCE_DIR}/tests/pre-tokenizer)
    llama_build_and_test(test-sampling.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-sampling-topk-penalties.cpp  LABEL behavior)
    llama_build_and_test(test-reasoning-budget.cpp  LABEL behavior)
    llama_build_and_test(test-grammar-parser.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-grammar-integration.cpp  LABEL behavior)
    llama_build_and_test(test-llama-grammar.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-batch-alloc.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-kv-cache.cpp LABEL behavior)
    target_include_directories(test-kv-cache PRIVATE ${PROJECT_SOURCE_DIR}/src)
    llama_build_and_test(test-chat.cpp  LABEL behavior  WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    llama_build_and_test(test-dfly-fusion.cpp LABEL behavior)
    target_include_directories(test-chat PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-chat PRIVATE server-context)
    llama_build_and_test(test-server-component.cpp  LABEL behavior)
    target_include_directories(test-server-component PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-server-component PRIVATE server-context)
    llama_build_and_test(test-json-schema-to-grammar.cpp  LABEL behavior)

    if (NOT GGML_BACKEND_DL)
        llama_build(test-quantize-stats.cpp)
    endif()

    llama_build(test-gbnf-validator.cpp LINK llama)

    # build test-tokenizer-1-bpe target once and add many tests
    llama_build(test-tokenizer-1-bpe.cpp)

    # TODO: disabled due to slowness
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-aquila     LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-aquila.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-falcon     LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-falcon.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-gpt-2      LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-2.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-gpt-neox   LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-neox.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-llama-bpe  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf --ignore-merges)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-mpt        LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-mpt.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-refact     LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-refact.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-starcoder  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-starcoder.gguf)

    # build test-tokenizer-1-spm target once and add many tests
    llama_build(test-tokenizer-1-spm.cpp)

    llama_test(test-tokenizer-1-spm  NAME test-tokenizer-1-llama-spm  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-spm.gguf)
    #llama_test(test-tokenizer-1-spm  NAME test-tokenizer-1-baichuan  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-baichuan.gguf)

    # llama_build_and_test(test-double-float.cpp) # SLOW

    # TODO: after `test-llama-archs` is refactored to not link internal symbols, we can move all related tests out of
    #       this branch and run them on all platforms
    llama_build(test-llama-archs.cpp)

    set(MODEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-models/")
    file(MAKE_DIRECTORY "${MODEL_DIR}")

    llama_test(
        test-llama-archs
        NAME test-generate-models
        LABEL "main behavior backend"
        ARGS -o "${MODEL_DIR}"
    )
    set_tests_properties(test-generate-models PROPERTIES
        FIXTURES_SETUP generate-models
    )

    # Target model for test-speculative-rejection-sampling
    set(SPEC_TARGET_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-speculative-models/target")
    file(MAKE_DIRECTORY "${SPEC_TARGET_DIR}")
    llama_test(
        test-llama-archs
        NAME test-generate-speculative-target
        LABEL main
        ARGS -a llama -s 999 -o "${SPEC_TARGET_DIR}"
    )
    set_tests_properties(
        test-generate-speculative-target
        PROPERTIES FIXTURES_SETUP speculative-model
    )

    # To avoid recreating the model use the fixture exclude any option:
    # -FA "^speculative-model$"
    llama_build_and_test(test-speculative-rejection-sampling.cpp ARGS
        -m "${SPEC_TARGET_DIR}/llama-dense.gguf")
    set_tests_properties(test-speculative-rejection-sampling PROPERTIES FIXTURES_REQUIRED speculative-model)

    # Test context state handling across all architectures, using the generated dummy models
    llama_test(
        test-llama-context
        LABEL "main behavior backend"
        ARGS --models "${MODEL_DIR}"
    )
    # abort on graph reallocations that the initial reserve should have covered
    set_tests_properties(test-llama-context PROPERTIES
        FIXTURES_REQUIRED generate-models
        ENVIRONMENT "GGML_SCHED_DEBUG_REALLOC=1"
    )

    llama_build_and_test(test-kv-mean-center.cpp LABEL behavior)
    llama_build(test-fusion.cpp)
endif()

# (upstream's unconditional llama_build(test-llama-archs.cpp) was dropped here:
# the fork builds it inside the WIN32 guard above, and keeping both duplicated
# the target. rebranch P2 stitch fix.)

if (GGML_CPU AND (NOT WIN32 OR NOT BUILD_SHARED_LIBS))
    llama_build(test-fp8.cpp)
    set(FP8_MODEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-models-fp8")
    file(MAKE_DIRECTORY "${FP8_MODEL_DIR}")
    llama_test(test-llama-archs NAME test-generate-fp8-models LABEL "main behavior backend"
        ARGS -a llama -s 1 -o "${FP8_MODEL_DIR}")
    set_tests_properties(test-generate-fp8-models PROPERTIES FIXTURES_SETUP fp8-models)
    llama_test(test-fp8 NAME test-fp8-requantize LABEL "main behavior backend"
        ARGS --models "${FP8_MODEL_DIR}")
    set(FP8_KV_MODEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-models-fp8-kv")
    file(MAKE_DIRECTORY "${FP8_KV_MODEL_DIR}")
    llama_test(test-llama-archs NAME test-generate-fp8-kv-models LABEL "main behavior backend"
        ARGS -a "^(llama|gemma3)$" -s 1 -o "${FP8_KV_MODEL_DIR}")
    set_tests_properties(test-generate-fp8-kv-models PROPERTIES FIXTURES_SETUP fp8-kv-models)
    llama_test(test-fp8 NAME test-fp8-kv LABEL "main behavior backend"
        ARGS --models "${FP8_KV_MODEL_DIR}" --kv)
    set_tests_properties(test-fp8-requantize PROPERTIES FIXTURES_REQUIRED fp8-models)
    set_tests_properties(test-fp8-kv PROPERTIES FIXTURES_REQUIRED fp8-kv-models)
endif()

# (the unindented generate-models / speculative-target / test-llama-context /
# test-fusion block from upstream was dropped here: the fork's WIN32-guarded
# block above already carries the identical definitions plus test-kv-mean-center;
# keeping both duplicated every target and broke any LLAMA_BUILD_TESTS=ON
# configure. rebranch P2 stitch fix.)

llama_build_and_test(test-chat-peg-parser.cpp peg-parser/simple-tokenize.cpp  LABEL behavior)
llama_build_and_test(test-jinja.cpp  LABEL behavior)
llama_test(test-jinja  NAME test-jinja-py  ARGS -py  LABEL "python behavior")
llama_test_cmd(python3
    NAME test-conversion-fp8
    LABEL "python behavior"
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
    ARGS -m unittest discover -s tests -p test_conversion_fp8.py -v
)
llama_test_cmd(python3
    NAME test-kv-cache-scales
    LABEL "python behavior"
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
    ARGS -m unittest discover -s tests -p test_kv_cache_scales.py -v
)
llama_build_and_test(test-json-schema.cpp  LABEL behavior)
llama_build_and_test(test-chat-auto-parser.cpp  LABEL behavior  WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
llama_build_and_test(test-chat-template.cpp  LABEL behavior)
# debug tool for chat template differential analysis (not registered as a test, run it manually)
llama_build(test-chat-analysis.cpp)
llama_build_and_test(test-log.cpp  LABEL behavior)
llama_build_and_test(
    test-peg-parser.cpp
    peg-parser/simple-tokenize.cpp
    peg-parser/test-basic.cpp
    peg-parser/test-gbnf-generation.cpp
    peg-parser/test-json-parser.cpp
    peg-parser/test-python-dict-parser.cpp
    peg-parser/test-unicode.cpp
    peg-parser/tests.h
    LABEL behavior
)

if (NOT ${CMAKE_SYSTEM_PROCESSOR} MATCHES "s390x")
    set(MODEL_NAME "stories15M-q4_0.gguf")
    set(MODEL_HASH "SHA256=66967fbece6dbe97886593fdbb73589584927e29119ec31f08090732d1861739")
else()
    set(MODEL_NAME "stories15M-be.Q4_0.gguf")
    set(MODEL_HASH "SHA256=9aec857937849d976f30397e97eb1cabb53eb9dcb1ce4611ba8247fb5f44c65d")
endif()
set(MODEL_DEST "${CMAKE_BINARY_DIR}/${MODEL_NAME}")

add_test(NAME test-download-model COMMAND ${CMAKE_COMMAND}
    -DREPO=ggml-org-dev/stories15M
    -DDEST=${MODEL_DEST}
    -DNAME=${MODEL_NAME}
    -DHASH=${MODEL_HASH}
    -P ${PROJECT_SOURCE_DIR}/cmake/download-models.cmake
)
set_tests_properties(test-download-model PROPERTIES FIXTURES_SETUP test-download-model)

# the context state cases against a real model, the sweep above uses the generated dummy ones
llama_test(test-llama-context  NAME test-llama-context-model  LABEL "model behavior backend"  ARGS -m "${MODEL_DEST}")
set_tests_properties(test-llama-context-model PROPERTIES FIXTURES_REQUIRED test-download-model)

llama_build_and_test(test-thread-safety.cpp  LABEL "main backend"  ARGS -m "${MODEL_DEST}" -ngl 99 -p "The meaning of life is" -n 128 -c 256 -ub 32 -np 4 -t 2)
set_tests_properties(test-thread-safety PROPERTIES FIXTURES_REQUIRED test-download-model)

llama_build_and_test(test-arg-parser.cpp  LABEL behavior)
llama_build_and_test(test-quantize-target.cpp  LABEL quantize  LINK llama)
llama_build_and_test(test-model-resolution.cpp  LABEL behavior)
llama_build_and_test(test-mtp-catchup-batch.cpp LABEL behavior)
llama_build_and_test(test-ngram-cache-short.cpp LABEL behavior)
# Shared-library allocation interposition is validated on Linux.
if (NOT BUILD_SHARED_LIBS OR CMAKE_SYSTEM_NAME STREQUAL "Linux")
    llama_build_and_test(test-ngram-cache-draft.cpp LABEL behavior)
endif()
# the test serves its repos from an httplib server, and the library links it privately
target_link_libraries(test-model-resolution PRIVATE cpp-httplib)

if (NOT LLAMA_SANITIZE_ADDRESS AND NOT GGML_SCHED_NO_REALLOC)
  # TODO: repair known memory leaks
  llama_build_and_test(test-opt.cpp  LABEL "main behavior backend"  LINK ggml)
endif()
llama_build_and_test(test-moe-weighted-reduce.cpp)
if (GGML_METAL AND NOT GGML_BACKEND_DL)
    # calls the Metal backend's graph optimizer and fusion table directly
    llama_build_and_test(test-metal-graph-optimize.cpp  LABEL "main behavior backend"  LINK ggml ggml-metal)
    target_include_directories(test-metal-graph-optimize PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src ${PROJECT_SOURCE_DIR}/ggml/src/ggml-metal)
endif()
llama_build_and_test(test-prism-hadamard-skip.cpp  LABEL "main behavior")

llama_build(test-backend-ops.cpp LINK ggml Threads::Threads)
llama_build(test-backend-allreduce.cpp LINK ggml)

# MoE cache internal ops and compute buffer borrowing
llama_build_and_test(test-moe-cache-ops.cpp)

llama_build_and_test(test-sleep.cpp LINK ggml)
llama_build_and_test(test-backend-sched.cpp LINK ggml)

if (BUILD_SHARED_LIBS)
    llama_build_and_test(test-llama-mmap.cpp ${PROJECT_SOURCE_DIR}/src/llama-impl.cpp ${PROJECT_SOURCE_DIR}/src/llama-mmap.cpp LABEL behavior)
    target_compile_definitions(test-llama-mmap PRIVATE LLAMA_BUILD)
else()
    llama_build_and_test(test-llama-mmap.cpp LABEL behavior)
endif()

llama_build_and_test(test-tiled-mulmat.cpp  LABEL "main behavior backend"  LINK ggml)
llama_build_and_test(test-model-load-cancel.cpp LABEL "model behavior")
llama_build_and_test(test-autorelease.cpp       LABEL "model behavior")
llama_build_and_test(test-backend-sampler.cpp   LABEL "model behavior backend")

if (APPLE)
    llama_build(test-rset-release.cpp)
    llama_build_and_test(test-host-buffer-release.cpp LINK ggml)
endif()

if (NOT GGML_BACKEND_DL AND GGML_CPU)
    # these tests use the backends directly and cannot be built with dynamic loading
    llama_build_and_test(test-barrier.cpp  LABEL "main behavior"  LINK ggml)
    llama_build_and_test(test-quantize-fns.cpp  LABEL "main behavior"  LINK ggml)
    llama_build_and_test(test-quantize-perf.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-rope.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-col2im-1d.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-conv-1d.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-gelu-quick.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-ptq1_0-element-map.cpp LABEL behavior LINK ggml)
    llama_build_and_test(test-ptq1_0-cuda-dot.cpp LABEL behavior LINK ggml)
    llama_build_and_test(test-pq2-row-shapes.cpp LABEL behavior LINK ggml)
endif()

# libmtmd
llama_build_and_test(test-mtmd-c-api.c  LABEL behavior  LINK mtmd)

llama_build_and_test(test-mtmd-impl.cpp  LABEL behavior  LINK mtmd llama-common)

llama_build_and_test(test-mtmd-model.cpp  LABEL "behavior backend"  LINK mtmd)

# GGUF model data fetcher library for tests that need real model metadata
# Only compile when cpp-httplib has SSL support (CPPHTTPLIB_OPENSSL_SUPPORT)
if (TARGET cpp-httplib)
    get_target_property(_cpp_httplib_defs cpp-httplib INTERFACE_COMPILE_DEFINITIONS)
    if (_cpp_httplib_defs MATCHES "CPPHTTPLIB_OPENSSL_SUPPORT")
        add_library(gguf-model-data STATIC gguf-model-data.cpp)
        target_link_libraries(gguf-model-data PRIVATE llama-common cpp-httplib)
        target_include_directories(gguf-model-data PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

        add_executable(test-gguf-model-data test-gguf-model-data.cpp)
        target_link_libraries(test-gguf-model-data PRIVATE gguf-model-data llama-common)
        llama_test(test-gguf-model-data  LABEL "model behavior")

        # test-quant-type-selection requires gguf-model-data for remote model metadata
        llama_build_and_test(test-quant-type-selection.cpp  LABEL "model behavior"  LINK llama)
        target_link_libraries(test-quant-type-selection PRIVATE gguf-model-data)
        target_compile_definitions(test-quant-type-selection PRIVATE
            SNAPSHOT_DIR="${CMAKE_CURRENT_SOURCE_DIR}/snapshots")
    endif()
endif()

# dummy executable - not installed
get_filename_component(TEST_TARGET test-c.c NAME_WE)
add_executable(${TEST_TARGET} test-c.c)
target_link_libraries(${TEST_TARGET} PRIVATE llama)

if (NOT LLAMA_USE_SYSTEM_GGML)
    # Need non-public ggml{,-backend}-impl.h
    llama_build_and_test(test-gguf.cpp  LABEL behavior  LINK ggml)
    llama_build_and_test(test-alloc.cpp  LABEL "behavior backend"  LINK ggml)
    llama_build_and_test(test-backend-tensor.cpp LINK ggml)
endif()

llama_build(test-export-graph-ops.cpp)

# qwen35-looped gate tests: slot math, config validation, T clamp,
# rms_match/extrapolate algebra. Leaf 01 landed the symbols in
# src/models/qwen35-looped.cpp, so the binary links and runs (pure math,
# no model needed at runtime). Label looped keeps -R kvq counts intact.
llama_build_and_test(test-looped-config.cpp LABEL looped)

# issue #19: loop LoRA application - nonzero fixture build + bit-comparison
# tests. The fixture files are regenerated at build time from the checked-in
# generators; the test drives the llama API directly (no CLI subprocess).
find_package(Python3 QUIET COMPONENTS Interpreter)
if (Python3_Interpreter_FOUND)
    set(LOOPTINY "${CMAKE_CURRENT_BINARY_DIR}/tiny-looped.gguf")
    set(LOOPNZ   "${CMAKE_CURRENT_BINARY_DIR}/tiny-looped-nonzero.gguf")
    set(LOOPMIX  "${CMAKE_CURRENT_BINARY_DIR}/tiny-looped-mixer.gguf")
    set(LOOPMTP  "${CMAKE_CURRENT_BINARY_DIR}/mtp-looped.gguf")
    set(STOCKMTP "${CMAKE_CURRENT_BINARY_DIR}/stock-mtp-stock.gguf")
    set(STOCKT   "${CMAKE_CURRENT_BINARY_DIR}/tiny-stock.gguf")
    set(TINYGEN  "${PROJECT_SOURCE_DIR}/tools/loopedqwen-convert/make_tiny_gguf.py")
    set(NZPATCH  "${PROJECT_SOURCE_DIR}/tools/loopedqwen-convert/patch_nonzero_lora.py")
    add_custom_command(
        OUTPUT "${LOOPTINY}" "${STOCKT}"
        COMMAND Python3::Interpreter "${TINYGEN}" --out "${CMAKE_CURRENT_BINARY_DIR}/tiny.gguf"
        DEPENDS "${TINYGEN}"
        VERBATIM)
    # gh #69: same looped fixture with loop.coda_attach_at_t1=1 for the T=1
    # attach gates, then the nonzero LoRA patch (zero adapters are numerically
    # identity, so the attach must be observable through nonzero coda values)
    set(LOOPT1 "${CMAKE_CURRENT_BINARY_DIR}/t1-looped.gguf")
    set(LOOPT1NZ "${CMAKE_CURRENT_BINARY_DIR}/tiny-looped-t1-nz.gguf")
    add_custom_command(
        OUTPUT "${LOOPT1}"
        COMMAND Python3::Interpreter "${TINYGEN}" --flavor looped --coda-t1
            --out "${CMAKE_CURRENT_BINARY_DIR}/t1.gguf"
        DEPENDS "${TINYGEN}"
        VERBATIM)
    add_custom_command(
        OUTPUT "${LOOPT1NZ}"
        COMMAND Python3::Interpreter "${NZPATCH}" "${LOOPT1}" "${LOOPT1NZ}"
        DEPENDS "${NZPATCH}" "${LOOPT1}"
        VERBATIM)
    add_custom_command(
        OUTPUT "${LOOPNZ}"
        COMMAND Python3::Interpreter "${NZPATCH}" "${LOOPTINY}" "${LOOPNZ}"
        DEPENDS "${NZPATCH}" "${LOOPTINY}"
        VERBATIM)
    add_custom_command(
        OUTPUT "${LOOPMIX}"
        COMMAND Python3::Interpreter "${NZPATCH}" "${LOOPTINY}" "${LOOPMIX}" --no-lora
        DEPENDS "${NZPATCH}" "${LOOPTINY}"
        VERBATIM)
    # issue #21: looped fixture with the MTP sidecar (staged-hidden draft test)
    add_custom_command(
        OUTPUT "${LOOPMTP}"
        COMMAND Python3::Interpreter "${TINYGEN}" --flavor looped --mtp
            --out "${CMAKE_CURRENT_BINARY_DIR}/mtp.gguf"
        DEPENDS "${TINYGEN}"
        VERBATIM)
    # issue #21: stock fixture with an MTP block (graph_mtp bit-unchanged proof)
    add_custom_command(
        OUTPUT "${STOCKMTP}"
        COMMAND Python3::Interpreter "${TINYGEN}" --flavor stock --mtp
            --out "${CMAKE_CURRENT_BINARY_DIR}/stock-mtp.gguf"
        DEPENDS "${TINYGEN}"
        VERBATIM)
    add_custom_target(looped-lora-fixtures DEPENDS "${LOOPTINY}" "${LOOPNZ}" "${LOOPMIX}" "${LOOPMTP}" "${STOCKMTP}" "${STOCKT}" "${LOOPT1NZ}")
    llama_build_and_test(test-looped-lora.cpp LABEL behavior ARGS
        "${LOOPNZ}" "${LOOPMIX}" "${LOOPTINY}" "${STOCKT}" "${LOOPT1NZ}")
    add_dependencies(test-looped-lora looped-lora-fixtures)

    # gh88: graph-node dump tool (not a test; run manually with LLAMA_DOT_DUMP)
    llama_build(test-gh88-dump.cpp)

    # issue #21: staged-hidden MTP draft on the looped graph
    llama_build_and_test(test-looped-mtp.cpp LABEL behavior ARGS "${LOOPMTP}")
    add_dependencies(test-looped-mtp looped-lora-fixtures)

    # issue #179: drafter slot-reset contract (request B independent of request
    # A's drafter state) on the same MTP fixture
    llama_build_and_test(test-spec-slot-contract.cpp LABEL behavior ARGS "${LOOPMTP}")
    add_dependencies(test-spec-slot-contract looped-lora-fixtures)

    # issue #20 (scoped): golden-output harness. Layer 1 = python oracle
    # (make_goldens.py) vs the engine overlay helpers; layer 2 = bit-exact
    # regression pins of the engine on these same fixtures. Goldens live in
    # tools/loopedqwen-convert/tests/goldens/ (checked in); refresh flow in
    # that dir's README.
    # issue #38: layer-2 pins are CPU-arch specific (NEON vs AVX reduction
    # order). The manifest is keyed by arch (rows-<arch>/); the host arch is
    # baked in via CMAKE_SYSTEM_PROCESSOR, and a host with no pin set SKIPs
    # (exit 77) instead of failing with 1-4 ULP drift.
    set(LOOPED_PIN_ARCH "${CMAKE_SYSTEM_PROCESSOR}")
    if (LOOPED_PIN_ARCH MATCHES "^(aarch64|arm64|ARM64)$")
        set(LOOPED_PIN_ARCH "aarch64")
    elseif (LOOPED_PIN_ARCH MATCHES "^(x86_64|AMD64|amd64)$")
        set(LOOPED_PIN_ARCH "x86_64")
    endif()
    set(GOLDENS_DIR "${PROJECT_SOURCE_DIR}/tools/loopedqwen-convert/tests/goldens")
    llama_build_and_test(test-looped-golden.cpp LABEL behavior ARGS
        "--check" "${GOLDENS_DIR}/overlay_goldens.json" "${GOLDENS_DIR}/engine_pins.json"
        "${LOOPNZ}" "${LOOPMIX}" "${LOOPTINY}")
    add_dependencies(test-looped-golden looped-lora-fixtures)
    target_link_libraries(test-looped-golden PRIVATE vendor::nlohmann)
    target_compile_definitions(test-looped-golden PRIVATE
        LOOPED_GOLDEN_ARCH="${LOOPED_PIN_ARCH}")
    set_tests_properties(test-looped-golden PROPERTIES
        SKIP_REGULAR_EXPRESSION "issue #38: no layer-2 pin set")

    # regeneration helper (not a ctest): rebuild this target after #23 eps or
    # any overlay-math change, then commit the goldens dir. issue #38: pins are
    # arch-specific, so the fold writes rows-<arch>/ and merges the arch entry
    # into engine_pins.json without touching other arches' sets.
    add_custom_target(looped-goldens-refresh
        COMMAND $<TARGET_FILE:test-looped-golden> --dump "${CMAKE_CURRENT_BINARY_DIR}/goldens-dump"
            "${LOOPNZ}" "${LOOPMIX}" "${LOOPTINY}"
        COMMAND Python3::Interpreter "${GOLDENS_DIR}/make_goldens.py"
            --pins-from "${CMAKE_CURRENT_BINARY_DIR}/goldens-dump"
            --arch "${LOOPED_PIN_ARCH}"
            --out "${GOLDENS_DIR}"
        DEPENDS test-looped-golden looped-lora-fixtures
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        VERBATIM)

    # plans/sparse-prefill leaf 05: flag-off identity + flag-on engagement for
    # the key-norm proxy sparse prefill. Needs the 8192-context looped fixture
    # (the sparse seam gates on n_kv >= 4096); drives the llama API directly.
    add_custom_command(
        OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/big-looped.gguf"
        COMMAND ${CMAKE_COMMAND} -E env LOOPED_TINY_CTX=8192
            Python3::Interpreter "${TINYGEN}" --flavor looped
            --out "${CMAKE_CURRENT_BINARY_DIR}/big-looped.gguf"
        DEPENDS "${TINYGEN}"
        VERBATIM)
    llama_build_and_test(test-looped-sparse-smoke.cpp LABEL behavior ARGS
        "${CMAKE_CURRENT_BINARY_DIR}/big-looped.gguf" "4200")
    add_dependencies(test-looped-sparse-smoke looped-lora-fixtures)
    set_tests_properties(test-looped-sparse-smoke PROPERTIES
        ENVIRONMENT "LLAMA_Q35_SPARSE_PREFILL=")

    # plans/sparse-prefill leaf 02: hybrid_idx wiring smoke. Flag off keeps the
    # dense hybrid, flag on instantiates llama_memory_hybrid_idx (the tiny
    # looped fixture works: the wiring smoke decodes 64 tokens, no 8K ctx).
    llama_build_and_test(test-looped-hybrid-idx-wiring.cpp LABEL behavior ARGS
        "${CMAKE_CURRENT_BINARY_DIR}/tiny-looped.gguf")
    add_dependencies(test-looped-hybrid-idx-wiring looped-lora-fixtures)
    set_tests_properties(test-looped-hybrid-idx-wiring PROPERTIES
        ENVIRONMENT "LLAMA_Q35_QUEST=")
endif()

# posmask leaf 00T test gate (plans/posmask/). Links the deliberately-red
# stubs (tests/posmask-stubs/) so the binaries run and assert RED while the
# C1/C2/C3 APIs are unimplemented; leaf 01 flips POSMASK_API_AVAILABLE and
# the stub TU compiles away, making the suite assert against the real APIs.
llama_build_and_test(test-flash-attn-posmask.cpp posmask-stubs/posmask-stubs.cpp
    LABEL posmask LINK ggml)
target_include_directories(test-flash-attn-posmask PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/../include)

if (NOT WIN32 OR NOT BUILD_SHARED_LIBS)
    # internal headers (llama_cparams, llama_model hparams), like batch-alloc
    llama_build_and_test(test-llama-posmask-eligibility.cpp posmask-stubs/posmask-stubs.cpp
        LABEL posmask LINK llama)
    target_include_directories(test-llama-posmask-eligibility PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

    # kvq leaf 03 (F6): eligibility predicate table; links the real llama lib
    # (the predicate lives in llama-graph.cpp, no stubs needed after leaf 01)
    llama_build_and_test(test-llama-kvq-eligibility.cpp
        LABEL kvq LINK llama)
    target_include_directories(test-llama-kvq-eligibility PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/../src)

    # posmask leaf 05 (C6): text-only ubatch check + sticky vision degrade units
    llama_build_and_test(test-llama-posmask-mrope.cpp posmask-stubs/posmask-stubs.cpp
        LABEL posmask LINK llama)
    target_include_directories(test-llama-posmask-mrope PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

    # ws53 fix: posmask can_reuse must resolve params.mctx through the recorded
    # sub-context role (type-confusion SIGSEGV regression)
    llama_build_and_test(test-llama-posmask-reuse-lifetime.cpp posmask-stubs/posmask-stubs.cpp
        LABEL posmask LINK llama)
    target_include_directories(test-llama-posmask-reuse-lifetime PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

    # issue #16: build_attn_mha must warn when FA was requested but the node
    # falls back to the dense mul_mat path (graph-build decision, CPU observable)
    llama_build_and_test(test-llama-fa-fallback-warn.cpp
        LABEL "behavior fa-fallback" LINK llama)
    target_include_directories(test-llama-fa-fallback-warn PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
endif()

# kvq-no-loop leaf 00T test gate (plans/kvq-no-loop/): the F1-F3 engagement
# matrix + T3 loop guard. The e2e cells need the tiny looped fixture (same
# generator as test-looped-lora); the fixture target is defined below, so the
# registration rides after it and the test runs with a generated GGUF argument.
if (Python3_Interpreter_FOUND)
    set(KVQGATE "${CMAKE_CURRENT_BINARY_DIR}/kvq-gate-looped.gguf")
    add_custom_command(
        OUTPUT "${KVQGATE}"
        COMMAND Python3::Interpreter "${TINYGEN}" --flavor looped --out "${CMAKE_CURRENT_BINARY_DIR}/kvq-gate.gguf"
        DEPENDS "${TINYGEN}"
        VERBATIM)
    add_custom_target(kvq-gate-fixtures DEPENDS "${KVQGATE}")
    llama_build_and_test(test-kvq-gate.cpp LABEL kvq ARGS "${KVQGATE}")
    add_dependencies(test-kvq-gate kvq-gate-fixtures)
endif()

# kvq-no-loop leaf 00T test gate (plans/kvq-no-loop/): the C2/C3 prefill-async
# rows (F5-F6). RED at link until leaf 03a lands prefill_poll_async (undefined
# symbol); the pure kvq_test_* cells run CPU-only, the store cells skip with an
# explicit marker on a host without a kvq-capable device.
llama_build_and_test(test-kvq-prefill-async.cpp
    LABEL kvq LINK llama)
target_include_directories(test-kvq-prefill-async PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/../src)

# kvq arc v1 test gate (plans/kvq-followups/04-arc-v1 leaf 01T). Encodes CB1
# (arc_enabled / kvq_arc_state / arc_pick_victim / arc_admit) and CB2 (env-off
# identity) before the implementation exists; RED at link until leaf 02/03 land
# the arc symbols. The pure kvq_test_place_rows cells (identity parity on the
# shared LRU core, the pure-LRU tie rule) run CPU-only, the store cells skip
# with an explicit marker on a host without a kvq-capable device.
llama_build_and_test(test-kvq-arc.cpp
    LABEL kvq LINK llama)
target_include_directories(test-kvq-arc PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/../src)

# kvq leaf 00T test gate (plans/kvq/). Leaf 01 landed the real headers, so
# KVQ_API_AVAILABLE flips and the stub TU compiles away; the codec symbols
# come from the production TU (src/llama-kvq-codec.cpp, CA-4 orchestrator
# append to LLAMA_CORE_SOURCES pending - linked directly here meanwhile).
# kvq leaf 02a: fused attention vs the CPU reference oracle (F4 gate cells).
# CPU cells run everywhere; CUDA cells run only when the device gate accepts
# the node (sm_80+ from 02a, sm_70 after 02b), declined cells print a line.
llama_build_and_test(test-kvq-attn.cpp ../src/llama-kvq-codec.cpp
    LABEL kvq LINK ggml)
target_include_directories(test-kvq-attn PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/../include ${CMAKE_CURRENT_SOURCE_DIR}/../src)
set_source_files_properties(test-kvq-attn.cpp PROPERTIES COMPILE_OPTIONS "-Wno-strict-overflow")

# gh #65 regression: the ship shape (D=256, n_rep 6, L 2 -> N=16) must launch and match the oracle.
llama_build_and_test(test-kvq-attn-n16.cpp ../src/llama-kvq-codec.cpp
    LABEL kvq LINK ggml)
target_include_directories(test-kvq-attn-n16 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/../include ${CMAKE_CURRENT_SOURCE_DIR}/../src)
set_source_files_properties(test-kvq-attn-n16.cpp PROPERTIES COMPILE_OPTIONS "-Wno-strict-overflow")

# F10: the C5b band gate (gh #75) - pins tool defaults, proves pass+fail
llama_build_and_test(test-kvq-quality-band.cpp
    LABEL kvq LINK ggml)

llama_build_and_test(test-kvq-codec.cpp ../src/llama-kvq-codec.cpp
    LABEL kvq LINK ggml)
target_include_directories(test-kvq-codec PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/../include ${CMAKE_CURRENT_SOURCE_DIR}/../src)
set_source_files_properties(test-kvq-codec.cpp PROPERTIES COMPILE_OPTIONS "-Wno-strict-overflow")

# kvq issue #67 round 3: f16 resident tiles - tile write (WMMA fragment-cell map),
# feed emulation vs plain dot, fallback/dense identity (CPU-only cells)
llama_build_and_test(test-kvq-f16tiles.cpp
    LABEL kvq LINK ggml)
target_include_directories(test-kvq-f16tiles PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/../include ${CMAKE_CURRENT_SOURCE_DIR}/../src)
set_source_files_properties(test-kvq-f16tiles.cpp PROPERTIES COMPILE_OPTIONS "-Wno-strict-overflow")

# kvq leaf 00T fidelity harness (dump/compare/self-test + simulated-kvq mode)
# kvq-ref.h defers to the production codec (leaf 01), so the codec TU rides
# the link line until the orchestrator appends it to LLAMA_CORE_SOURCES (CA-4).
llama_build_and_test(test-kvq-fidelity.cpp ../src/llama-kvq-codec.cpp
    LABEL kvq LINK llama-common)
target_include_directories(test-kvq-fidelity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/../include ${CMAKE_CURRENT_SOURCE_DIR}/../src)
set_source_files_properties(test-kvq-fidelity.cpp PROPERTIES COMPILE_OPTIONS "-Wno-strict-overflow")

# kvq leaf 04 (CA-16): host-tier store/pool units. T1-T8 CPU-only must pass;
# T9-T13 print an explicit skip on a CPU-only host. The pool TU rides the link
# line until the orchestrator appends llama-kvq-store.cpp/llama-kvq-pool.cpp to
# LLAMA_CORE_SOURCES (CA-4; store.cpp needs a GPU ring cache, so only the pool
# TU links here).
llama_build_and_test(test-kvq-store.cpp ../src/llama-kvq-pool.cpp
    LABEL kvq LINK llama-common)
target_include_directories(test-kvq-store PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/../include ${CMAKE_CURRENT_SOURCE_DIR}/../src)

# issue #83: the auto-bits quality-at-budget controller - policy unit tests on
# injected stat sequences; CPU-only, header-only under test
llama_build_and_test(test-kvq-autobits.cpp
    LABEL kvq LINK ggml)
target_include_directories(test-kvq-autobits PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/../include ${CMAKE_CURRENT_SOURCE_DIR}/../src)

# plans/sparse-prefill leaf 01: the Quest page scorer - bound factorization vs
# brute force, selection coverage of the true top by attention score, the first
# page and the neighbor window boundaries, the short-selection edge, the head
# sum and the GQA grouping. CPU-only.
llama_build_and_test(test-quest-scorer.cpp ../src/llama-quest-scorer.cpp
    LABEL sparse LINK ggml)
target_include_directories(test-quest-scorer PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/../include ${CMAKE_CURRENT_SOURCE_DIR}/../src)

# issue #83: the CPU e2e cell - the real publish-fit path (kvq_test_fit_unit)
# with the frob probe live, 3 publish events, decision lines captured
llama_build_and_test(test-kvq-autobits-e2e.cpp ../src/llama-kvq-pool.cpp
    LABEL kvq LINK llama-common)
target_include_directories(test-kvq-autobits-e2e PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/../include ${CMAKE_CURRENT_SOURCE_DIR}/../src)

# gh #121b: the LLAMA_KVQ_SCAN_FORCE_MMA dispatch predicate pins (CPU-only, no CUDA;
# mirrors the kvq_scan_force_mma_ready_cc gate arithmetic of the Ampere tile scan)
llama_build_and_test(test-kvq-scan-mma-dispatch.cpp
    LABEL kvq LINK ggml)
target_include_directories(test-kvq-scan-mma-dispatch PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/../include ${CMAKE_CURRENT_SOURCE_DIR}/../src)

if (TARGET gguf-model-data)
    target_link_libraries(test-export-graph-ops PRIVATE gguf-model-data)
    target_compile_definitions(test-export-graph-ops PRIVATE LLAMA_HF_FETCH)
endif()
