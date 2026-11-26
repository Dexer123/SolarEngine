from ursina.shader import Shader

sun_lit_shader = Shader(name='sun_lit_shader', language=Shader.GLSL,
vertex='''
#version 140
uniform mat4 p3d_ModelViewProjectionMatrix;
uniform mat4 p3d_ModelMatrix;
in vec4 p3d_Vertex;
in vec3 p3d_Normal;
in vec2 p3d_MultiTexCoord0;
out vec2 texcoord;
out vec3 rotated_pos;

void main() {
    // в вершинном шейдере передай дальше не нормаль, а позицию вершины модели p3d_Vertex.xyz, повёрнутую в мировые оси (mat3(p3d_ModelMatrix) * ...);
    gl_Position = p3d_ModelViewProjectionMatrix * p3d_Vertex;
    texcoord = p3d_MultiTexCoord0;
    rotated_pos = mat3(p3d_ModelMatrix) * p3d_Vertex.xyz;
}
''',
fragment='''
#version 140
uniform sampler2D p3d_Texture0;
uniform vec4 p3d_ColorScale;
uniform vec3 sun_dir;      // единичное направление на Солнце, оси Ursina - задаём из Python
uniform float ambient;
in vec2 texcoord;
in vec3 rotated_pos;
out vec4 fragColor;

void main() {
    vec4 tex = texture(p3d_Texture0, texcoord) * p3d_ColorScale;
    vec3 n = normalize(rotated_pos);
    float brightness = max(dot(n, sun_dir), 0.0);
    fragColor = vec4(tex.rgb * (ambient + (1.0 - ambient) * brightness), tex.a);
}
''')