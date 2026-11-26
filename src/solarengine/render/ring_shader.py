from ursina.shader import Shader

ring_shader = Shader(name='ring_shader', language=Shader.GLSL,
vertex='''
#version 140
uniform mat4 p3d_ModelViewProjectionMatrix;
uniform mat4 p3d_ModelMatrix;
in vec4 p3d_Vertex;
in vec2 p3d_MultiTexCoord0;
out vec2 texcoord;
out vec3 p_rel;   // точка кольца относительно центра Сатурна, мировые оси, в радиусах Сатурна

void main() {
    gl_Position = p3d_ModelViewProjectionMatrix * p3d_Vertex;
    texcoord = p3d_MultiTexCoord0;
    vec3 off = mat3(p3d_ModelMatrix) * p3d_Vertex.xyz;   // от центра Сатурна, мировые единицы
    float R = 0.5 * length(mat3(p3d_ModelMatrix)[0]);
    p_rel = off / R;
}
''',
fragment='''
#version 140
uniform sampler2D p3d_Texture0;
uniform vec4 p3d_ColorScale;
uniform vec3 sun_dir;
uniform float ambient;
in vec2 texcoord;
in vec3 p_rel;
out vec4 fragColor;

void main() {
    vec4 tex = texture(p3d_Texture0, texcoord) * p3d_ColorScale;
    float t = dot(p_rel, sun_dir);
    bool in_shadow = t < 0.0 && length(p_rel - sun_dir * t) < 1.0;
    float lit = in_shadow ? 0.0 : 1.0;
    fragColor = vec4(tex.rgb * (ambient + (1.0 - ambient) * lit), tex.a);
}
''')