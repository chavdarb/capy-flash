# Components own targets and dependencies; source manifests remain explicit.
add_subdirectory(core)
add_subdirectory(artifact)
add_subdirectory(text)
add_subdirectory(media)
add_subdirectory(ops)
add_subdirectory(runtime)
# After runtime: the model families add their Programs and instances to ninfer_engine.
add_subdirectory(models)

if(NINFER_BUILD_PRODUCT_SUPPORT)
  add_subdirectory(product)
  add_subdirectory(serve)
endif()

# Tests and benchmarks link the engine through one shared library holding, whole, every static
# library declared up to here (src/ and the bundled third_party/ code): one copy of the device code
# instead of one per executable (ninfer_link_engine). The RDC archives bring the device link they
# resolved themselves. The product programs keep linking the archives.
if(BUILD_TESTING OR NINFER_BUILD_BENCHMARKS)
  ninfer_static_libraries(${PROJECT_SOURCE_DIR} archives)
  # A shared library needs a source of its own; all of its code comes from the archives.
  file(CONFIGURE OUTPUT ninfer_shared.cpp CONTENT "// Code from the archives linked whole.\n")
  add_library(ninfer_shared SHARED ${CMAKE_CURRENT_BINARY_DIR}/ninfer_shared.cpp)
  if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" OR CMAKE_CXX_COMPILER_ID STREQUAL "Clang" OR
     CMAKE_CXX_COMPILER_ID STREQUAL "NVIDIA")
    # CMake 3.28 rejects $<LINK_LIBRARY:WHOLE_ARCHIVE,...> when an archive is also reached with the
    # default feature through another archive's link interface. The raw linker flags are equivalent
    # and work on every required CMake version.
    target_link_libraries(ninfer_shared
      PRIVATE -Wl,--whole-archive ${archives} -Wl,--no-whole-archive
      # Engine headers expose the CUDA runtime API, which tests and benchmarks call directly.
      INTERFACE CUDA::cudart)
  else()
    list(JOIN archives "," whole)
    target_link_libraries(ninfer_shared
      PRIVATE "$<LINK_LIBRARY:WHOLE_ARCHIVE,${whole}>"
      INTERFACE CUDA::cudart)
  endif()
  target_link_options(ninfer_shared PRIVATE LINKER:--no-undefined)
  set_target_properties(ninfer_shared PROPERTIES
    NINFER_ARCHIVES "${archives}"
    NINFER_DEVICE_CODE ON)
endif()
