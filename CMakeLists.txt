cmake_minimum_required(VERSION 3.25)
project(PhenexAi_GPU LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# MLX-Bibliothek und aktiven Programmcode getrennt referenzieren.
set(PHENEX_MLX_DIR "${CMAKE_CURRENT_SOURCE_DIR}/External/mlx")
set(PHENEX_TRAIN_DIR "${CMAKE_CURRENT_SOURCE_DIR}/Train")
if(NOT EXISTS "${PHENEX_TRAIN_DIR}/main.cpp")
    message(FATAL_ERROR "Train-Quellordner fehlt: ${PHENEX_TRAIN_DIR}")
endif()

set(MLX_BUILD_METAL ON CACHE BOOL "" FORCE)
set(MLX_METAL_JIT ON CACHE BOOL "" FORCE)
set(MLX_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(MLX_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(MLX_BUILD_PYTHON_BINDINGS OFF CACHE BOOL "" FORCE)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)

add_subdirectory("${PHENEX_MLX_DIR}" "mlx")
file(GLOB GPU_HEADERS CONFIGURE_DEPENDS "${PHENEX_TRAIN_DIR}/*.h")

set(PHENEX_TRAIN_SOURCES
    "${PHENEX_TRAIN_DIR}/Attention.cpp"
    "${PHENEX_TRAIN_DIR}/Core.cpp"
    "${PHENEX_TRAIN_DIR}/Dataset.cpp"
    "${PHENEX_TRAIN_DIR}/Embedding.cpp"
    "${PHENEX_TRAIN_DIR}/FeedForward.cpp"
    "${PHENEX_TRAIN_DIR}/Generation.cpp"
    "${PHENEX_TRAIN_DIR}/LanguageModel.cpp"
    "${PHENEX_TRAIN_DIR}/LayerNorm.cpp"
    "${PHENEX_TRAIN_DIR}/RMSNorm.cpp"
    "${PHENEX_TRAIN_DIR}/Optimizer.cpp"
    "${PHENEX_TRAIN_DIR}/PositionEncoding.cpp"
    "${PHENEX_TRAIN_DIR}/Tokenizer.cpp"
    "${PHENEX_TRAIN_DIR}/Trainer.cpp"
    "${PHENEX_TRAIN_DIR}/TransformerBlock.cpp"
)

add_library(phenex_train STATIC ${PHENEX_TRAIN_SOURCES} ${GPU_HEADERS})
target_include_directories(phenex_train PUBLIC "${PHENEX_TRAIN_DIR}")
target_link_libraries(phenex_train PUBLIC mlx)

add_executable(PhenexAi_GPU "${PHENEX_TRAIN_DIR}/main.cpp")
target_link_libraries(PhenexAi_GPU PRIVATE phenex_train)
target_compile_definitions(PhenexAi_GPU PRIVATE
    PHENEX_PROJECT_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
)

add_executable(gpu_checks "${PHENEX_TRAIN_DIR}/tests.cpp")
target_link_libraries(gpu_checks PRIVATE phenex_train)

foreach(target PhenexAi_GPU gpu_checks)
    set_target_properties(${target} PROPERTIES
        XCODE_GENERATE_SCHEME TRUE
        XCODE_SCHEME_WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    )
endforeach()
source_group(TREE "${PHENEX_TRAIN_DIR}" PREFIX "Train" FILES ${GPU_HEADERS} ${PHENEX_TRAIN_SOURCES} "${PHENEX_TRAIN_DIR}/main.cpp" "${PHENEX_TRAIN_DIR}/tests.cpp")
