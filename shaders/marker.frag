#version 450 core

layout(push_constant) uniform PushConstants {
    mat4 model;
    vec4 color;
} marker;

layout(location = 0) out vec4 out_color;

void main() {
    // Маркер просто светится чистым цветом лампочки из ImGui
    out_color = marker.color; 
}
