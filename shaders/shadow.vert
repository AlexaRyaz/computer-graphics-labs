#version 450 core

// ЛР4: depth-only проход карты теней.
// На вход подаётся только позиция вершины: цвет, нормали и UV для записи
// глубины не нужны. Поэтому у конвейера нет ни цветовых вложений, ни
// фрагментного шейдера.

layout(location = 0) in vec3 in_position;

layout(push_constant) uniform ShadowPushConstants {
    mat4 light_view_projection;
    mat4 model;
} pc;

void main() {
    gl_Position = pc.light_view_projection * pc.model * vec4(in_position, 1.0);
}
