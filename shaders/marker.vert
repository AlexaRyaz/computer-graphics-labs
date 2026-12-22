#version 450 core

layout(location = 0) in vec3 in_position;

// Используем Push-константы для мгновенного изменения позиции каждого маркера
layout(push_constant) uniform PushConstants {
    mat4 model;
    vec4 color;
} marker;

layout(std140, set = 0, binding = 0) uniform SceneUniforms {
    mat4 view_projection;
} scene;

void main() {
    // Умножаем на view_projection сцены и на индивидуальную модельную матрицу маркера
    gl_Position = scene.view_projection * marker.model * vec4(in_position, 1.0);
}
