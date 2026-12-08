idf_component_register(
    SRCS "main.cpp"
    INCLUDE_DIRS "." "../../common"
    REQUIRES esp_timer driver
)
# Embed exported INT8 .espdl artifact directly in flash rodata when built with ESP-IDF:
# target_add_binary_data(${COMPONENT_TARGET} "../../experiments/exported_policy/autopilot_actor_int8.espdl" BINARY)
