cmake_minimum_required(VERSION 3.25)
project(PhenexAi_GPU LANGUAGES C CXX OBJCXX)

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
    "${PHENEX_TRAIN_DIR}/VisionTrainer.cpp"
    "${PHENEX_TRAIN_DIR}/MultimodalModel.cpp"
    "${PHENEX_TRAIN_DIR}/MultimodalDataset.cpp"
    "${PHENEX_TRAIN_DIR}/VisionFeatureCache.cpp"
    "${PHENEX_TRAIN_DIR}/VisionProjector.cpp"
    "${PHENEX_TRAIN_DIR}/VisionEncoder.cpp"
    "${PHENEX_TRAIN_DIR}/BackgroundTrainer.cpp"
    "${PHENEX_TRAIN_DIR}/TrainingControl.cpp"
    "${PHENEX_TRAIN_DIR}/Thermal.mm"
    "${PHENEX_TRAIN_DIR}/Attention.cpp"
    "${PHENEX_TRAIN_DIR}/Core.cpp"
    "${PHENEX_TRAIN_DIR}/Dataset.cpp"
    "${PHENEX_TRAIN_DIR}/Embedding.cpp"
    "${PHENEX_TRAIN_DIR}/FeedForward.cpp"
    "${PHENEX_TRAIN_DIR}/Generation.cpp"
    "${PHENEX_TRAIN_DIR}/ImageProcessor.cpp"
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
target_link_libraries(phenex_train PUBLIC mlx nlohmann_json::nlohmann_json "-framework Foundation" "-framework IOKit" "-framework ImageIO" "-framework CoreGraphics")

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

# Python desktop app: C++ remains responsible for model loading and GPU inference.
find_package(Threads REQUIRED)
add_executable(phenex_chat_backend "${CMAKE_CURRENT_SOURCE_DIR}/Chat/Backend.cpp")
target_link_libraries(phenex_chat_backend PRIVATE phenex_train Threads::Threads)
set_target_properties(phenex_chat_backend PROPERTIES XCODE_GENERATE_SCHEME TRUE)

add_executable(phenex_background_train "${PHENEX_TRAIN_DIR}/BackgroundMain.cpp")
target_link_libraries(phenex_background_train PRIVATE phenex_train Threads::Threads)
set_target_properties(phenex_background_train PROPERTIES XCODE_GENERATE_SCHEME TRUE)
add_executable(background_checks "${PHENEX_TRAIN_DIR}/BackgroundTests.cpp")
target_link_libraries(background_checks PRIVATE phenex_train Threads::Threads)

add_executable(image_processor_checks "${PHENEX_TRAIN_DIR}/tests/ImageProcessorTests.cpp")
target_link_libraries(image_processor_checks PRIVATE phenex_train)

add_executable(PhenexVision "${PHENEX_TRAIN_DIR}/VisionMain.cpp")
target_link_libraries(PhenexVision PRIVATE phenex_train Threads::Threads)
target_compile_definitions(PhenexVision PRIVATE PHENEX_PROJECT_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
set_target_properties(PhenexVision PROPERTIES XCODE_GENERATE_SCHEME TRUE)
add_executable(vision_checks "${PHENEX_TRAIN_DIR}/tests/VisionTests.cpp")
target_link_libraries(vision_checks PRIVATE phenex_train)

add_executable(phenex_vision_backend "${CMAKE_CURRENT_SOURCE_DIR}/Chat/ImageBackend.cpp")
target_link_libraries(phenex_vision_backend PRIVATE phenex_train Threads::Threads)
set_target_properties(phenex_vision_backend PROPERTIES XCODE_GENERATE_SCHEME TRUE)

add_executable(mixed_training_checks "${PHENEX_TRAIN_DIR}/tests/MixedTrainingTests.cpp")
target_link_libraries(mixed_training_checks PRIVATE phenex_train Threads::Threads)
