# Inkling 2 frontend: tokenizer, chat template, prompt preparation and output sessions behind the
# Engine's frontend contract. A library of its own, linked by the inkling2 model instance; it uses
# CancellationView from ninfer_runtime_support, which the Engine links.
add_library(ninfer_inkling2_frontend STATIC
  "${CMAKE_CURRENT_LIST_DIR}/frontend/tokenizer.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/chat_template.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/output_parser.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/output_session.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/processor.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/image.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/prompt_layout.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/frontend.cpp"
)
ninfer_internal_includes(ninfer_inkling2_frontend)
# Fine Unicode categories of the o200k pre-tokenization come from utf8proc directly.
target_include_directories(ninfer_inkling2_frontend PRIVATE ${PROJECT_SOURCE_DIR}/third_party)
target_link_libraries(ninfer_inkling2_frontend PUBLIC ninfer_text ninfer_jinja ninfer::json)
# The request-side image path (frontend/image.cpp) decodes through the house FFmpeg primitive. It is
# a PRIVATE dependency: image.h does not name media/decode, only image.cpp does.
target_link_libraries(ninfer_inkling2_frontend PRIVATE ninfer_media_decode)
# plan_load cross-checks the `vision` component's stored processor_config.json against the
# VisionConfig with frontend::check_processor_config (frontend/image.h): an acyclic direction, the
# frontend library references no model-loading symbol.
target_link_libraries(ninfer_model_loading PRIVATE ninfer_inkling2_frontend)
