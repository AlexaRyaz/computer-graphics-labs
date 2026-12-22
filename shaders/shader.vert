#version 450 core

// Входные атрибуты из буфера вершин
layout(location = 0) in vec3 in_position;
layout(location = 1) in vec3 in_normal;
layout(location = 2) in vec2 in_uv;

// Данные для фрагментного шейдера
layout(location = 0) out vec3 out_world_pos;
layout(location = 1) out vec3 out_normal;
layout(location = 2) out vec2 out_uv;

// Набор №0: общие данные сцены
layout(std140, set = 0, binding = 0) uniform SceneUniforms {
    mat4 view_projection;
    vec4 camera_position;
    vec4 ambient;
    vec4 light_direction;
    vec4 light_color_intensity;
    uvec4 light_counts;

    // ЛР4: матрицы света и параметры теней.
    mat4 light_view_projection;
    mat4 spot_light_view_projection;
    vec4 shadow_params;
    vec4 shadow_extra;

} scene;

// Набор №1: свойства конкретной модели (динамический UBO)
layout(std140, set = 1, binding = 0) uniform ModelUniforms {
    mat4 model;
    mat4 normal_matrix;
    vec4 tint;
    vec4 specular;   // rgb — цвет блика, w — shininess
    vec4 params;     // x — сила specular, y — сила emissive
} object;

void main() {
    vec4 world_pos = object.model * vec4(in_position, 1.0);
    out_world_pos = world_pos.xyz;

    out_normal = normalize(mat3(object.normal_matrix) * in_normal);
    out_uv = in_uv;

    gl_Position = scene.view_projection * world_pos;
}
