#version 450 core

layout(location = 0) in vec3 in_world_pos;
layout(location = 1) in vec3 in_normal;
layout(location = 2) in vec2 in_uv;

layout(location = 0) out vec4 out_color;

layout(std140, set = 0, binding = 0) uniform SceneUniforms {
    mat4 view_projection;
    vec4 camera_position;
    vec4 ambient;
    vec4 light_direction;
    vec4 light_color_intensity;
    uvec4 light_counts;
} scene;

layout(std140, set = 1, binding = 0) uniform ModelUniforms {
    mat4 model;
    mat4 normal_matrix;
    vec4 tint;
    vec4 specular;
    vec4 params;
} object;

layout(set = 1, binding = 1) uniform sampler2D albedo_texture;
layout(set = 1, binding = 2) uniform sampler2D specular_texture;
layout(set = 1, binding = 3) uniform sampler2D emissive_texture;

layout(push_constant) uniform PushConstants {
    float time;
    uint  flags;      // bit 0 — включить эффект
    uint  mode;       // 0 — emboss, 1 — chromatic
    float strength;   // сила эффекта
    vec4  tint;       // цветовая модуляция
} pc;

struct PointLight {
    vec4 position;
    vec4 color;
    vec4 atten;
};

struct SpotLight {
    vec4 position;
    vec4 direction;
    vec4 color;
    vec4 atten;
    vec4 angles;
};

layout(std430, set = 0, binding = 1) readonly buffer PointLightBuffer {
    PointLight lights[];
} point_light_buffer;

layout(std430, set = 0, binding = 2) readonly buffer SpotLightBuffer {
    SpotLight lights[];
} spot_light_buffer;


float effectAmount() {
    return clamp(pc.strength / 3.0, 0.0, 1.0);
}

float luminance(vec3 color) {
    return dot(color, vec3(0.299, 0.587, 0.114));
}

vec2 getDistortedUV(vec2 uv) {
    if ((pc.flags & 1u) == 0u) {
        return uv;
    }
    float t = effectAmount();
    if (pc.mode == 2u) {
        // закручивание по спирали к центру грани
        vec2 center = vec2(0.5);
        vec2 p = uv - center;
        float r = length(p);

        float twist = max(0.0, 1.0 - r * 1.4);
        float angle = twist * twist * (4.0 * t) + pc.time * 1.2 * t * twist;
        float s = sin(angle);
        float c = cos(angle);
        vec2 rotated = vec2(p.x * c - p.y * s, p.x * s + p.y * c);
        return clamp(center + rotated, 0.0, 1.0);
    }
    vec2 drift = vec2(sin(pc.time * 0.31), cos(pc.time * 0.27)) * 0.02 * t;
    return clamp(uv + drift, 0.0, 1.0);
}

vec3 sampleAlbedo(vec2 uv) {
    vec3 result;

    if ((pc.flags & 1u) == 0u) {
        result = texture(albedo_texture, uv).rgb;
    } else if (pc.mode == 0u) {
        // Emboss / рельеф: разность яркостей двух сдвинутых выборок
        float t = effectAmount();
        float delta = 0.0015 + 0.010 * t;

        vec2 light_dir = vec2(cos(pc.time * 0.6), sin(pc.time * 0.6));
        vec2 drift = vec2(sin(pc.time * 0.31), cos(pc.time * 0.27)) * 0.02 * t;
        vec2 base_uv = uv + drift;

        float ahead  = luminance(texture(albedo_texture, base_uv + light_dir * delta).rgb);
        float behind = luminance(texture(albedo_texture, base_uv - light_dir * delta).rgb);

        vec3 base = texture(albedo_texture, base_uv).rgb;
        float relief = (ahead - behind) * (1.0 + 6.0 * t);
        vec3 embossed = clamp(base + vec3(relief) * 1.2, 0.0, 1.0);

        result = mix(texture(albedo_texture, uv).rgb, embossed, t);
    } else if (pc.mode == 2u) {
        float t = effectAmount();
        vec2 swirl_uv = getDistortedUV(uv);
        vec3 base = texture(albedo_texture, swirl_uv).rgb;

        vec2 inner_uv = mix(swirl_uv, vec2(0.5), 0.03 * t);
        vec3 trail = texture(albedo_texture, inner_uv).rgb;
        result = mix(base, (base + trail) * 0.55, t);
    } else {
        // Chromatic aberration: каналы R и B сдвигаются в противоположные стороны
        float t = effectAmount();

        vec2 p = uv - 0.5;
        vec2 drift = vec2(sin(pc.time * 0.35), cos(pc.time * 0.29)) * 0.015 * t;
        vec2 center = clamp(uv + drift, 0.0, 1.0);

        vec2 direction = normalize(p + vec2(1e-5))
                       + vec2(cos(pc.time * 0.8), sin(pc.time * 0.8)) * 0.6;

        float amount = t * 0.030 * (0.4 + length(p));
        amount *= 0.7 + 0.3 * sin(pc.time * 1.4);

        result.r = texture(albedo_texture, clamp(center + direction * amount, 0.0, 1.0)).r;
        result.g = texture(albedo_texture, center).g;
        result.b = texture(albedo_texture, clamp(center - direction * amount, 0.0, 1.0)).b;

        result = mix(texture(albedo_texture, uv).rgb, result, t);
    
    }

    return result * pc.tint.rgb;
}

void main() {
    vec2 effect_uv = getDistortedUV(in_uv);
    vec3 albedo = sampleAlbedo(in_uv) * object.tint.rgb;

    vec3 specular_mask = texture(specular_texture, effect_uv).rgb;
    vec3 raw_emissive = texture(emissive_texture, effect_uv).rgb;

    // В линейном пространстве фон космоса < 0.03, а звёзды > 0.05
    float star_mask = smoothstep(0.04, 0.25, luminance(raw_emissive));
    vec3 emissive = raw_emissive * star_mask;

    vec3 N = normalize(in_normal);
    vec3 V = normalize(scene.camera_position.xyz - in_world_pos);

    vec3 L_sun = normalize(-scene.light_direction.xyz);
    vec3 sun_color = scene.light_color_intensity.rgb * scene.light_color_intensity.w;

    float shininess = max(object.specular.w, 1.0);

    vec3 ambient_part = scene.ambient.rgb * albedo;

    float diff_sun = max(dot(N, L_sun), 0.0);
    vec3 total_diffuse = diff_sun * albedo * sun_color;
    vec3 total_specular = vec3(0.0);

    if (diff_sun > 0.0) {
        vec3 H_sun = normalize(L_sun + V);
        float spec_factor = pow(max(dot(N, H_sun), 0.0), shininess);
        total_specular += spec_factor * object.specular.rgb * specular_mask * object.params.x * sun_color;
    }

    uint point_count = scene.light_counts.x;
    uint spot_count  = scene.light_counts.y;

    // Точечные источники
    for (uint i = 0; i < point_count; ++i) {
        PointLight light = point_light_buffer.lights[i];

        vec3 light_vec = light.position.xyz - in_world_pos;
        float dist = length(light_vec);
        vec3 L = normalize(light_vec);

        float attenuation = 1.0 / (light.atten.x + light.atten.y * dist + light.atten.z * dist * dist);
        vec3 cur_light_color = light.color.rgb * light.color.w * attenuation;

        float diff_factor = max(dot(N, L), 0.0);
        total_diffuse += diff_factor * albedo * cur_light_color;

        if (diff_factor > 0.0) {
            vec3 H = normalize(L + V);
            float spec_factor = pow(max(dot(N, H), 0.0), shininess);
            total_specular += spec_factor * object.specular.rgb * specular_mask * object.params.x * cur_light_color;
        }
    }

    // Прожекторы
    for (uint i = 0; i < spot_count; ++i) {
        SpotLight spot = spot_light_buffer.lights[i];

        vec3 light_vec = spot.position.xyz - in_world_pos;
        float dist = length(light_vec);
        vec3 L = normalize(light_vec);
        vec3 spot_dir = normalize(spot.direction.xyz);

        float current_cos = dot(-L, spot_dir);

        if (current_cos > spot.angles.y) {
            float attenuation = 1.0 / (spot.atten.x + spot.atten.y * dist + spot.atten.z * dist * dist);
            float inner_cos = spot.angles.x;
            float outer_cos = spot.angles.y;
            float intensity = clamp((current_cos - outer_cos) / (inner_cos - outer_cos), 0.0, 1.0);

            vec3 cur_spot_color = spot.color.rgb * spot.color.w * attenuation * intensity;

            float diff_factor = max(dot(N, L), 0.0);
            total_diffuse += diff_factor * albedo * cur_spot_color;

            if (diff_factor > 0.0) {
                vec3 H = normalize(L + V);
                float spec_factor = pow(max(dot(N, H), 0.0), shininess);
                total_specular += spec_factor * object.specular.rgb * specular_mask * object.params.x * cur_spot_color;
            }
        }
    }

    // Отладочный режим: выводим только вклад блика в градациях серого.
    // Так видно, где specular-карта и положение лампы дают блик.
    if ((pc.flags & 2u) != 0u) {
        float s = clamp(max(max(total_specular.r, total_specular.g),
                            total_specular.b), 0.0, 1.0);
        out_color = vec4(vec3(pow(s, 1.0 / 2.2)), 1.0);
        return;
    }

    // Emissive добавляется после расчёта Блинн-Фонга и не участвует в освещении.
    vec3 result_color = ambient_part + total_diffuse + total_specular
                      + emissive * object.params.y;

    result_color = pow(max(result_color, vec3(0.0)), vec3(1.0 / 2.2));

    out_color = vec4(result_color, 1.0);
}
