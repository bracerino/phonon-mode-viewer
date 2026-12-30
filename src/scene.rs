//! OpenGL renderer of the structure: lit spheres, bonds, cones, and trajectories computed on the GPU.
//! Everything is drawn into an off-screen multisampled image, used for the screen, PNG and video.
use eframe::glow::{self, HasContext};
use glam::{Mat4, Quat, Vec2, Vec3};
use std::sync::Arc;

const FOV: f32 = 30.0 * std::f32::consts::PI / 180.0;
/// Segments of one trajectory ellipse.
const TRAJ_N: i32 = 128;

#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Camera {
    pub target: Vec3,
    pub rot: Quat,
    /// Half of the height of the view at the target (Å): the zoom.
    pub half: f32,
}

impl Default for Camera {
    fn default() -> Self {
        Self { target: Vec3::ZERO, rot: Quat::IDENTITY, half: 10.0 }
    }
}

impl Camera {
    pub fn looking_along(dir: Vec3, up: Vec3) -> Quat {
        let z = dir.normalize_or(Vec3::Z);
        let mut x = up.cross(z);
        if x.length() < 1e-4 {
            x = z.any_orthonormal_vector();
        }
        let x = x.normalize();
        Quat::from_mat3(&glam::Mat3::from_cols(x, z.cross(x), z)).normalize()
    }

    /// Move towards `goal`; true while still moving.
    pub fn follow(&mut self, goal: &Camera, dt: f32) -> bool {
        if self == goal {
            return false;
        }
        let f = 1.0 - (-dt * 14.0).exp();
        self.target = self.target.lerp(goal.target, f);
        self.rot = self.rot.slerp(goal.rot, f).normalize();
        self.half *= (goal.half / self.half).powf(f);
        if self.target.distance(goal.target) < 1e-4 * goal.half
            && self.rot.dot(goal.rot).abs() > 1.0 - 1e-7
            && (self.half / goal.half - 1.0).abs() < 1e-4
        {
            *self = *goal;
        }
        true
    }

    /// Drag in units of the view height.
    pub fn rotate(&mut self, d: Vec2) {
        self.rot = (self.rot * Quat::from_rotation_y(-d.x * 3.2) * Quat::from_rotation_x(-d.y * 3.2)).normalize();
    }

    /// World-space shift of a point of the view plane; n = -1..1 (y up).
    pub fn plane(&self, n: Vec2, aspect: f32) -> Vec3 {
        self.rot * Vec3::new(n.x * self.half * aspect, n.y * self.half, 0.0)
    }

    pub fn zoom_at(&mut self, factor: f32, n: Vec2, aspect: f32, limits: (f32, f32)) {
        let half = (self.half / factor).clamp(limits.0, limits.1);
        self.target += self.plane(n, aspect) * (1.0 - half / self.half);
        self.half = half;
    }

    fn matrices(&self, aspect: f32, persp: bool, radius: f32) -> (Mat4, Mat4) {
        let r = radius + self.target.length();
        let dist = if persp { self.half / (FOV / 2.0).tan() } else { 2.0 * r + 10.0 };
        let view = Mat4::from_rotation_translation(self.rot, self.target + self.rot * Vec3::Z * dist).inverse();
        let proj = if persp {
            Mat4::perspective_rh_gl(FOV, aspect, (dist - r).max(dist * 0.02), dist + r)
        } else {
            let (w, h) = (self.half * aspect, self.half);
            Mat4::orthographic_rh_gl(-w, w, -h, h, (dist - r).min(0.0), dist + r)
        };
        (view, proj)
    }

    /// Screen position -1..1 (y up) of a point.
    #[cfg(test)]
    pub fn project(&self, p: Vec3, aspect: f32, persp: bool, radius: f32) -> Vec2 {
        let (v, m) = self.matrices(aspect, persp, radius);
        (m * v).project_point3(p).truncate()
    }
}

/// One solid: the unit mesh is placed at `pos`, its y axis becomes `axis`, the cross-section has radius r.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Solid {
    pub pos: Vec3,
    pub axis: Vec3,
    pub r: f32,
    pub color: [f32; 4],
}

/// centre + re cos t + im sin t
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Traj {
    pub pos: Vec3,
    pub re: Vec3,
    pub im: Vec3,
    pub color: [f32; 3],
}

/// Corner of a free triangle.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Vertex {
    pub pos: Vec3,
    pub normal: Vec3,
    pub color: [f32; 4],
}

#[derive(Default)]
pub struct Scene {
    /// Faces of the polyhedra.
    pub faces: Vec<[Vertex; 3]>,
    pub spheres: Vec<Solid>,
    pub cylinders: Vec<Solid>,
    pub cones: Vec<Solid>,
    pub trajs: Vec<Traj>,
    /// Line width in points.
    pub traj_width: f32,
    /// Radius around the origin that contains everything.
    pub radius: f32,
}

pub struct View {
    pub size: (i32, i32),
    /// Pixels per point.
    pub scale: f32,
    pub persp: bool,
    pub bg: [f32; 3],
    /// Background at the edges of the view.
    pub bg2: [f32; 3],
    pub transparent: bool,
    /// Contact shadows (ambient occlusion).
    pub shading: bool,
}

struct GpuMesh {
    vao: glow::VertexArray,
    count: i32,
}

/// Multisampled image -> plain image + depth -> occlusion -> finished picture.
struct Target {
    msaa: glow::Framebuffer,
    buffers: [glow::Renderbuffer; 2], // colour, depth
    plain: glow::Framebuffer,
    image: glow::Texture,
    depth: glow::Texture,
    occlusion: glow::Framebuffer,
    ao: glow::Texture,
    out: glow::Framebuffer,
    tex: glow::Texture,
    size: (i32, i32),
}

pub struct Renderer {
    gl: Arc<glow::Context>,
    solid: glow::Program,
    line: glow::Program,
    instances: glow::Buffer,
    sphere: [GpuMesh; 2], // fine, coarse
    cylinder: GpuMesh,
    cone: GpuMesh,
    traj_vao: glow::VertexArray,
    face: glow::Program,
    face_vao: glow::VertexArray,
    ao: glow::Program,
    compose: glow::Program,
    flat: glow::Program,
    flat_vao: glow::VertexArray,
    empty_vao: glow::VertexArray,
    indices: glow::Buffer,
    screen: Target,
    export: Target,
    plot: Target,
    samples: i32,
    /// OpenGL runs on the processor: no costly effects on the screen.
    pub software: bool,
    max_size: i32,
}

const SOLID_VS: &str = r#"#version 330 core
layout(location=0) in vec3 v; layout(location=1) in vec3 n;
layout(location=2) in vec3 pos; layout(location=3) in vec3 axis; layout(location=4) in float r; layout(location=5) in vec4 color;
uniform mat4 view; uniform mat4 proj;
out vec3 vn; out vec3 vp; out vec4 vc;
void main() {
  float len = max(length(axis), 1e-9);
  vec3 a = axis / len;
  vec3 x = normalize(abs(a.y) < 0.9 ? cross(vec3(0,1,0), a) : cross(vec3(1,0,0), a));
  vec3 z = cross(x, a);
  vec4 p = view * vec4(pos + x * v.x * r + axis * v.y + z * v.z * r, 1);
  vn = mat3(view) * (x * n.x / r + a * n.y / len + z * n.z / r);
  vp = p.xyz; vc = color;
  gl_Position = proj * p;
}"#;
const FACE_VS: &str = r#"#version 330 core
layout(location=0) in vec3 pos; layout(location=1) in vec3 n; layout(location=2) in vec4 color;
uniform mat4 view; uniform mat4 proj;
out vec3 vn; out vec3 vp; out vec4 vc;
void main() {
  vec4 p = view * vec4(pos, 1);
  vn = mat3(view) * n; vp = p.xyz; vc = color;
  gl_Position = proj * p;
}"#;
/// Depth cue shared by the shaders: distant parts fade a little towards the background.
const FOG: &str = r#"
uniform vec2 fog; uniform vec3 bg;
vec3 faded(vec3 c, float z) { return mix(c, bg, 0.20 * smoothstep(0.25, 1.0, (-z - fog.x) / fog.y)); }
"#;
const SOLID_FS: &str = r#"
in vec3 vn; in vec3 vp; in vec4 vc; uniform float persp; out vec4 o;
void main() {
  vec3 n = normalize(vn), e = persp > 0.5 ? normalize(-vp) : vec3(0,0,1);
  if (dot(n, e) < 0.0) n = -n;
  vec3 key = normalize(vec3(-0.42, 0.68, 0.72));
  float lit = max(dot(n, key), 0.0), nh = max(dot(n, normalize(key + e)), 0.0);
  float edge = 1.0 - max(dot(n, e), 0.0), gloss = mix(0.2, 1.0, vc.a);
  vec3 c = vc.rgb * (0.50 + 0.62 * lit + 0.14 * n.y) + gloss * (0.62 * pow(nh, 60.0) + 0.16 * pow(nh, 9.0))
         + vec3(0.07, 0.10, 0.15) * edge * edge;
  o = vec4(faded(min(c, 1.0), vp.z), vc.a);
}"#;
const LINE_VS: &str = r#"#version 330 core
layout(location=0) in vec3 pos; layout(location=1) in vec3 re; layout(location=2) in vec3 im; layout(location=3) in vec3 color;
uniform mat4 view; uniform mat4 proj; uniform vec2 size; uniform float width; uniform int count;
out vec3 vc; out float across; out float z; out float along;
vec4 at(float t) { return proj * view * vec4(pos + re * cos(t) + im * sin(t), 1); }
void main() {
  const float TAU = 6.28318530718;
  float f = float(gl_VertexID / 2) / float(count), t = TAU * f, h = TAU / float(count);
  vec4 p = at(t), a = at(t - h), b = at(t + h);
  vec2 d = (b.xy / b.w - a.xy / a.w) * size;
  // at the turning points of a (nearly) linear motion use the direction of the long axis
  vec4 c = proj * view * vec4(pos, 1);
  vec2 far = (p.xy / p.w - c.xy / c.w) * size;
  if (length(d) < 0.12 * h * length(far)) d = far;
  d = length(d) > 1e-6 ? normalize(d) : vec2(1, 0);
  float side = (gl_VertexID % 2 == 0) ? -1.0 : 1.0;
  p.xy += vec2(-d.y, d.x) * side * width / size * p.w;
  gl_Position = p;
  vc = color; along = f; across = side; z = (view * vec4(pos, 1)).z;
}"#;
const LINE_FS: &str = r#"
in vec3 vc; in float across; in float z; in float along; out vec4 o;
void main() {
  float up = sqrt(max(1.0 - across * across, 0.0));                     // shaded like a round tube
  vec3 c = vc * (0.62 + 0.42 * up) + 0.20 * pow(max(1.0 - abs(across + 0.30), 0.0), 6.0);
  o = vec4(faded(mix(bg, min(c, 1.0), 0.55 + 0.45 * along), z), 1);    // stronger along the direction of motion
}"#;
const SCREEN_VS: &str = r#"#version 330 core
out vec2 uv;
void main() { uv = vec2(gl_VertexID == 1 ? 2 : 0, gl_VertexID == 2 ? 2 : 0); gl_Position = vec4(uv * 2.0 - 1.0, 0, 1); }"#;
/// Ambient occlusion from the depth image: darkens where atoms are close to each other.
const AO_FS: &str = r#"#version 330 core
in vec2 uv; out vec4 o;
uniform sampler2D depth; uniform mat4 proj; uniform mat4 inv; uniform vec2 size;
vec3 at(vec2 u) { vec4 h = inv * vec4(vec3(u, texture(depth, u).r) * 2.0 - 1.0, 1); return h.xyz / h.w; }
void main() {
  if (texture(depth, uv).r >= 1.0) { o = vec4(1); return; }
  const float R = 1.9; const int N = 20;
  vec3 p = at(uv); vec2 t = 1.0 / size;
  vec3 r = at(uv + vec2(t.x, 0)) - p, l = p - at(uv - vec2(t.x, 0)), u = at(uv + vec2(0, t.y)) - p, d = p - at(uv - vec2(0, t.y));
  vec3 n = normalize(cross(abs(r.z) < abs(l.z) ? r : l, abs(u.z) < abs(d.z) ? u : d));
  float w = (proj * vec4(p, 1)).w, px = clamp(R * proj[1][1] / w * 0.5 * size.y, 3.0, 0.2 * size.y);
  float turn = 6.2832 * fract(52.9829 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715)))), sum = 0.0;
  for (int i = 0; i < N; i++) {
    float a = turn + 2.39996 * float(i), s = sqrt((float(i) + 0.5) / float(N));
    vec3 v = at(uv + vec2(cos(a), sin(a)) * s * px * t) - p;
    float d2 = dot(v, v);
    sum += max(dot(v, n) - 0.03, 0.0) / (d2 + 0.12) * max(1.0 - d2 / (R * R), 0.0);
  }
  o = vec4(vec3(max(1.0 - 2.6 * sum / float(N), 0.0)), 1);
}"#;
const COMPOSE_FS: &str = r#"#version 330 core
in vec2 uv; out vec4 o;
uniform sampler2D image; uniform sampler2D ao; uniform sampler2D depth;
uniform vec3 bg; uniform vec3 bg2; uniform vec2 size; uniform float shade; uniform float solid;
void main() {
  vec4 c = texture(image, uv);
  if (shade > 0.0) {
    float z = texture(depth, uv).r, sum = 0.0, w = 0.0;
    for (int x = -2; x <= 2; x++) for (int y = -2; y <= 2; y++) {
      vec2 q = uv + vec2(x, y) / size;
      float k = abs(texture(depth, q).r - z) < 0.01 ? 1.0 : 0.02;
      sum += k * texture(ao, q).r; w += k;
    }
    c.rgb *= mix(1.0, sum / w, shade);
  }
  vec3 b = mix(bg, bg2, smoothstep(0.15, 0.85, length(uv - vec2(0.5, 0.56))));
  o = solid > 0.5 ? vec4(c.rgb + b * (1.0 - c.a), 1) : c;
}"#;
const FLAT_VS: &str = r#"#version 330 core
layout(location=0) in vec2 pos; layout(location=1) in vec2 uv; layout(location=2) in vec4 color;
uniform vec2 size; out vec4 vc;
void main() { vc = color; gl_Position = vec4(pos.x / size.x * 2.0 - 1.0, 1.0 - pos.y / size.y * 2.0, 0, 1); }"#;
const FLAT_FS: &str = r#"#version 330 core
in vec4 vc; out vec4 o;
void main() { o = vc; }"#;

fn bytes<T: Copy>(v: &[T]) -> &[u8] {
    // SAFETY: only used with repr(C) structs of f32 and plain numbers, which have no padding
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v)) }
}

/// Vertices (position, normal) and triangles of a body of revolution; profile = (radius, y, nr, ny), from the top.
fn revolve(profile: &[[f32; 4]], n: u32) -> (Vec<[f32; 6]>, Vec<u32>) {
    let (mut v, mut idx) = (vec![], vec![]);
    let m = profile.len() as u32;
    for k in 0..=n {
        let (s, c) = (std::f32::consts::TAU * k as f32 / n as f32).sin_cos();
        v.extend(profile.iter().map(|p| [p[0] * c, p[1], p[0] * s, p[2] * c, p[3], p[2] * s]));
        if k < n {
            for j in 0..m - 1 {
                let a = k * m + j;
                idx.extend([a, a + m, a + 1, a + 1, a + m, a + m + 1]);
            }
        }
    }
    (v, idx)
}

fn sphere_profile(n: usize) -> Vec<[f32; 4]> {
    (0..=n)
        .map(|k| {
            let (s, c) = (std::f32::consts::PI * k as f32 / n as f32).sin_cos();
            [s, c, s, c]
        })
        .collect()
}

impl Renderer {
    pub fn new(gl: Arc<glow::Context>) -> Result<Self, String> {
        unsafe {
            let instances = gl.create_buffer()?;
            let mesh = |(v, idx): (Vec<[f32; 6]>, Vec<u32>)| -> Result<GpuMesh, String> {
                let vao = gl.create_vertex_array()?;
                gl.bind_vertex_array(Some(vao));
                let vbo = gl.create_buffer()?;
                gl.bind_buffer(glow::ARRAY_BUFFER, Some(vbo));
                gl.buffer_data_u8_slice(glow::ARRAY_BUFFER, bytes(&v), glow::STATIC_DRAW);
                attributes(&gl, 0, &[3, 3], 0);
                let ebo = gl.create_buffer()?;
                gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, Some(ebo));
                gl.buffer_data_u8_slice(glow::ELEMENT_ARRAY_BUFFER, bytes(&idx), glow::STATIC_DRAW);
                gl.bind_buffer(glow::ARRAY_BUFFER, Some(instances));
                attributes(&gl, 2, &[3, 3, 1, 4], 1);
                Ok(GpuMesh { vao, count: idx.len() as i32 })
            };
            let sphere = [mesh(revolve(&sphere_profile(24), 40))?, mesh(revolve(&sphere_profile(10), 16))?];
            let cylinder = mesh(revolve(&[[1.0, 1.0, 1.0, 0.0], [1.0, 0.0, 1.0, 0.0]], 20))?;
            // the base disc is a separate ring of vertices: it has its own normal
            let cone = mesh(revolve(
                &[[0.0, 1.0, 1.0, 1.0], [1.0, 0.0, 1.0, 1.0], [1.0, 0.0, 0.0, -1.0], [0.0, 0.0, 0.0, -1.0]],
                24,
            ))?;
            let traj_vao = gl.create_vertex_array()?;
            gl.bind_vertex_array(Some(traj_vao));
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(instances));
            attributes(&gl, 0, &[3, 3, 3, 3], 1);
            let face_vao = gl.create_vertex_array()?;
            gl.bind_vertex_array(Some(face_vao));
            attributes(&gl, 0, &[3, 3, 4], 0);
            let empty_vao = gl.create_vertex_array()?;
            let flat_vao = gl.create_vertex_array()?;
            let indices = gl.create_buffer()?;
            gl.bind_vertex_array(Some(flat_vao));
            let stride = std::mem::size_of::<eframe::egui::epaint::Vertex>() as i32;
            for (loc, n, ty, norm, at) in [(0, 2, glow::FLOAT, false, 0), (1, 2, glow::FLOAT, false, 8), (2, 4, glow::UNSIGNED_BYTE, true, 16)] {
                gl.enable_vertex_attrib_array(loc);
                gl.vertex_attrib_pointer_f32(loc, n, ty, norm, stride, at);
            }
            gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, Some(indices));
            gl.bind_vertex_array(None);
            gl.bind_buffer(glow::ARRAY_BUFFER, None);
            let name = gl.get_parameter_string(glow::RENDERER).to_lowercase();
            let software = ["llvmpipe", "softpipe", "swrast", "gdi generic"].iter().any(|s| name.contains(s));
            if cfg!(feature = "selftest") {
                println!("OpenGL: {name}");
            }
            let samples = gl.get_parameter_i32(glow::MAX_SAMPLES).clamp(1, 8);
            let max_size =
                gl.get_parameter_i32(glow::MAX_TEXTURE_SIZE).min(gl.get_parameter_i32(glow::MAX_RENDERBUFFER_SIZE));
            Ok(Self {
                solid: program(&gl, SOLID_VS, &lit(SOLID_FS))?,
                line: program(&gl, LINE_VS, &lit(LINE_FS))?,
                screen: Target::new(&gl)?,
                export: Target::new(&gl)?,
                plot: Target::new(&gl)?,
                ao: program(&gl, SCREEN_VS, AO_FS)?,
                compose: program(&gl, SCREEN_VS, COMPOSE_FS)?,
                flat: program(&gl, FLAT_VS, FLAT_FS)?,
                flat_vao,
                empty_vao,
                indices,
                software,
                instances,
                sphere,
                cylinder,
                cone,
                traj_vao,
                face: program(&gl, FACE_VS, &lit(SOLID_FS))?,
                face_vao,
                samples,
                max_size,
                gl,
            })
        }
    }

    /// The pictures shown on the screen: structure, plot.
    pub fn textures(&self) -> [glow::Texture; 2] {
        [self.screen.tex, self.plot.tex]
    }

    /// Draw a mesh given in points into the plot texture.
    pub fn draw_plot(&mut self, m: &eframe::egui::Mesh, points: (f32, f32), scale: f32) -> Result<(), String> {
        let size = |x: f32| ((x * scale).round() as i32).clamp(1, self.max_size);
        unsafe {
            self.plot.resize(&self.gl, (size(points.0), size(points.1)), 1)?;
            let gl = &self.gl;
            gl.bind_framebuffer(glow::FRAMEBUFFER, Some(self.plot.out));
            state(gl, self.plot.size);
            gl.clear_color(0.0, 0.0, 0.0, 0.0);
            gl.clear(glow::COLOR_BUFFER_BIT);
            gl.enable(glow::BLEND);
            gl.blend_equation(glow::FUNC_ADD);
            gl.blend_func(glow::ONE, glow::ONE_MINUS_SRC_ALPHA); // premultiplied colours
            gl.use_program(Some(self.flat));
            gl.uniform_2_f32(gl.get_uniform_location(self.flat, "size").as_ref(), points.0, points.1);
            gl.bind_vertex_array(Some(self.flat_vao));
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(self.instances));
            gl.buffer_data_u8_slice(glow::ARRAY_BUFFER, bytes(&m.vertices), glow::STREAM_DRAW);
            gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, Some(self.indices));
            gl.buffer_data_u8_slice(glow::ELEMENT_ARRAY_BUFFER, bytes(&m.indices), glow::STREAM_DRAW);
            gl.draw_elements(glow::TRIANGLES, m.indices.len() as i32, glow::UNSIGNED_INT, 0);
            gl.bind_vertex_array(None);
            gl.bind_buffer(glow::ARRAY_BUFFER, None);
            gl.use_program(None);
            gl.bind_framebuffer(glow::FRAMEBUFFER, None);
        }
        Ok(())
    }

    pub fn max_size(&self) -> i32 {
        self.max_size
    }

    pub fn draw_screen(&mut self, s: &Scene, cam: &Camera, v: &View) -> Result<(), String> {
        unsafe {
            self.screen.resize(&self.gl, v.size, self.samples.min(4))?;
            self.draw(&self.screen, s, cam, v);
        }
        Ok(())
    }

    /// Draw into memory: RGBA rows from the top (premultiplied alpha).
    pub fn draw_image(&mut self, s: &Scene, cam: &Camera, v: &View) -> Result<Vec<u8>, String> {
        let (w, h) = v.size;
        let mut px = vec![0u8; (w * h * 4) as usize];
        unsafe {
            self.export.resize(&self.gl, v.size, self.samples)?;
            self.draw(&self.export, s, cam, v);
            let gl = &self.gl;
            gl.bind_framebuffer(glow::READ_FRAMEBUFFER, Some(self.export.out));
            gl.pixel_store_i32(glow::PACK_ALIGNMENT, 1);
            gl.read_pixels(0, 0, w, h, glow::RGBA, glow::UNSIGNED_BYTE, glow::PixelPackData::Slice(Some(&mut px)));
            gl.bind_framebuffer(glow::FRAMEBUFFER, None);
        }
        let row = w as usize * 4;
        let mut out = Vec::with_capacity(px.len());
        for r in px.chunks_exact(row).rev() {
            out.extend_from_slice(r);
        }
        Ok(out)
    }

    unsafe fn draw(&self, target: &Target, s: &Scene, cam: &Camera, v: &View) {
        let gl = &self.gl;
        let (w, h) = v.size;
        let (view, proj) = cam.matrices(w as f32 / h as f32, v.persp, s.radius);
        gl.bind_framebuffer(glow::FRAMEBUFFER, Some(target.msaa));
        state(gl, v.size);
        gl.enable(glow::DEPTH_TEST);
        gl.depth_func(glow::LEQUAL);
        gl.depth_mask(true);
        gl.clear_color(0.0, 0.0, 0.0, 0.0); // the background is added at the end
        gl.clear_depth_f32(1.0);
        gl.clear(glow::COLOR_BUFFER_BIT | glow::DEPTH_BUFFER_BIT);

        let set = |p: glow::Program| {
            gl.use_program(Some(p));
            let u = |n: &str| gl.get_uniform_location(p, n);
            gl.uniform_matrix_4_f32_slice(u("view").as_ref(), false, &view.to_cols_array());
            gl.uniform_matrix_4_f32_slice(u("proj").as_ref(), false, &proj.to_cols_array());
            gl.uniform_1_f32(u("persp").as_ref(), v.persp as i32 as f32);
            gl.uniform_2_f32(u("size").as_ref(), w as f32, h as f32);
            gl.uniform_1_f32(u("width").as_ref(), s.traj_width * v.scale);
            gl.uniform_1_i32(u("count").as_ref(), TRAJ_N);
            gl.uniform_3_f32(u("bg").as_ref(), v.bg[0], v.bg[1], v.bg[2]);
            let centre = -view.transform_point3(Vec3::ZERO).z;
            gl.uniform_2_f32(u("fog").as_ref(), centre - s.radius, 2.0 * s.radius);
        };
        gl.bind_buffer(glow::ARRAY_BUFFER, Some(self.instances));
        set(self.solid);
        let ball = &self.sphere[(s.spheres.len() > 3000) as usize];
        let kinds = [(ball, &s.spheres), (&self.cylinder, &s.cylinders), (&self.cone, &s.cones)];
        let draw = |m: &GpuMesh, list: &[Solid]| {
            if !list.is_empty() {
                gl.bind_vertex_array(Some(m.vao));
                gl.buffer_data_u8_slice(glow::ARRAY_BUFFER, bytes(list), glow::STREAM_DRAW);
                gl.draw_elements_instanced(glow::TRIANGLES, m.count, glow::UNSIGNED_INT, 0, list.len() as i32);
            }
        };
        for (mesh, list) in kinds {
            draw(mesh, &list.iter().filter(|i| i.color[3] >= 1.0).copied().collect::<Vec<_>>());
        }
        let shading = v.shading;
        if shading {
            // the shadows come from the solid parts only
            gl.bind_framebuffer(glow::READ_FRAMEBUFFER, Some(target.msaa));
            gl.bind_framebuffer(glow::DRAW_FRAMEBUFFER, Some(target.plain));
            gl.blit_framebuffer(0, 0, w, h, 0, 0, w, h, glow::DEPTH_BUFFER_BIT, glow::NEAREST);
            gl.bind_framebuffer(glow::FRAMEBUFFER, Some(target.msaa));
        }
        if !s.trajs.is_empty() {
            set(self.line);
            gl.bind_vertex_array(Some(self.traj_vao));
            gl.buffer_data_u8_slice(glow::ARRAY_BUFFER, bytes(&s.trajs), glow::STREAM_DRAW);
            gl.draw_arrays_instanced(glow::TRIANGLE_STRIP, 0, 2 * (TRAJ_N + 1), s.trajs.len() as i32);
        }
        // transparent parts: far to near. Solids write their depth, which hides their own back sides
        gl.enable(glow::BLEND);
        gl.blend_equation(glow::FUNC_ADD);
        gl.blend_func_separate(glow::SRC_ALPHA, glow::ONE_MINUS_SRC_ALPHA, glow::ONE, glow::ONE_MINUS_SRC_ALPHA);
        if !s.faces.is_empty() {
            let depth = |t: &[Vertex; 3]| t.iter().map(|v| view.transform_point3(v.pos).z).sum::<f32>();
            let mut f = s.faces.clone();
            f.sort_by(|a, b| depth(a).total_cmp(&depth(b)));
            set(self.face);
            gl.depth_mask(f[0][0].color[3] >= 1.0);
            gl.bind_vertex_array(Some(self.face_vao));
            gl.buffer_data_u8_slice(glow::ARRAY_BUFFER, bytes(&f), glow::STREAM_DRAW);
            gl.draw_arrays(glow::TRIANGLES, 0, 3 * f.len() as i32);
            gl.depth_mask(true);
        }
        set(self.solid);
        gl.enable(glow::CULL_FACE);
        gl.cull_face(glow::BACK);
        for (mesh, list) in kinds {
            let mut l: Vec<Solid> = list.iter().filter(|i| i.color[3] < 1.0).copied().collect();
            l.sort_by(|a, b| view.transform_point3(a.pos).z.total_cmp(&view.transform_point3(b.pos).z));
            draw(mesh, &l);
        }
        gl.bind_framebuffer(glow::READ_FRAMEBUFFER, Some(target.msaa));
        gl.bind_framebuffer(glow::DRAW_FRAMEBUFFER, Some(target.plain));
        gl.blit_framebuffer(0, 0, w, h, 0, 0, w, h, glow::COLOR_BUFFER_BIT, glow::NEAREST);

        state(gl, v.size);
        gl.bind_vertex_array(Some(self.empty_vao));
        let pass = |p: glow::Program, to: glow::Framebuffer, textures: &[(&str, glow::Texture)]| {
            gl.bind_framebuffer(glow::FRAMEBUFFER, Some(to));
            gl.use_program(Some(p));
            for (k, (name, t)) in textures.iter().enumerate() {
                gl.active_texture(glow::TEXTURE0 + k as u32);
                gl.bind_texture(glow::TEXTURE_2D, Some(*t));
                gl.uniform_1_i32(gl.get_uniform_location(p, name).as_ref(), k as i32);
            }
            let u = |n: &str| gl.get_uniform_location(p, n);
            gl.uniform_2_f32(u("size").as_ref(), w as f32, h as f32);
            gl.uniform_matrix_4_f32_slice(u("proj").as_ref(), false, &proj.to_cols_array());
            gl.uniform_matrix_4_f32_slice(u("inv").as_ref(), false, &proj.inverse().to_cols_array());
            gl.uniform_3_f32(u("bg").as_ref(), v.bg[0], v.bg[1], v.bg[2]);
            gl.uniform_3_f32(u("bg2").as_ref(), v.bg2[0], v.bg2[1], v.bg2[2]);
            gl.uniform_1_f32(u("shade").as_ref(), if shading { 0.45 } else { 0.0 });
            gl.uniform_1_f32(u("solid").as_ref(), !v.transparent as i32 as f32);
            gl.draw_arrays(glow::TRIANGLES, 0, 3);
        };
        if shading {
            pass(self.ao, target.occlusion, &[("depth", target.depth)]);
        }
        pass(self.compose, target.out, &[("image", target.image), ("ao", target.ao), ("depth", target.depth)]);
        for k in (0..3).rev() {
            gl.active_texture(glow::TEXTURE0 + k);
            gl.bind_texture(glow::TEXTURE_2D, None);
        }
        gl.bind_vertex_array(None);
        gl.bind_buffer(glow::ARRAY_BUFFER, None);
        gl.use_program(None);
        gl.bind_framebuffer(glow::FRAMEBUFFER, None);
    }
}

/// Fragment shader with the depth cue.
fn lit(fs: &str) -> String {
    format!("#version 330 core\n{FOG}{fs}")
}

/// Common state; egui leaves its own behind.
unsafe fn state(gl: &glow::Context, size: (i32, i32)) {
    gl.viewport(0, 0, size.0, size.1);
    for s in [glow::SCISSOR_TEST, glow::CULL_FACE, glow::DEPTH_TEST, glow::BLEND] {
        gl.disable(s);
    }
    gl.disable(glow::FRAMEBUFFER_SRGB); // the shaders write sRGB values; egui samples the texture as sRGB
    gl.enable(glow::MULTISAMPLE);
    gl.color_mask(true, true, true, true);
}

/// Interleaved f32 attributes from the bound buffer; divisor 1 = per instance.
unsafe fn attributes(gl: &glow::Context, first: u32, sizes: &[i32], divisor: u32) {
    let stride = sizes.iter().sum::<i32>() * 4;
    let mut offset = 0;
    for (k, n) in sizes.iter().enumerate() {
        let loc = first + k as u32;
        gl.enable_vertex_attrib_array(loc);
        gl.vertex_attrib_pointer_f32(loc, *n, glow::FLOAT, false, stride, offset);
        gl.vertex_attrib_divisor(loc, divisor);
        offset += n * 4;
    }
}

unsafe fn program(gl: &glow::Context, vs: &str, fs: &str) -> Result<glow::Program, String> {
    let p = gl.create_program()?;
    for (kind, src) in [(glow::VERTEX_SHADER, vs), (glow::FRAGMENT_SHADER, fs)] {
        let s = gl.create_shader(kind)?;
        gl.shader_source(s, src);
        gl.compile_shader(s);
        if !gl.get_shader_compile_status(s) {
            return Err(format!("shader: {}", gl.get_shader_info_log(s)));
        }
        gl.attach_shader(p, s);
        gl.delete_shader(s);
    }
    gl.link_program(p);
    if !gl.get_program_link_status(p) {
        return Err(format!("shader: {}", gl.get_program_info_log(p)));
    }
    Ok(p)
}

impl Target {
    unsafe fn new(gl: &glow::Context) -> Result<Self, String> {
        Ok(Self {
            msaa: gl.create_framebuffer()?,
            buffers: [gl.create_renderbuffer()?, gl.create_renderbuffer()?],
            plain: gl.create_framebuffer()?,
            image: gl.create_texture()?,
            depth: gl.create_texture()?,
            occlusion: gl.create_framebuffer()?,
            ao: gl.create_texture()?,
            out: gl.create_framebuffer()?,
            tex: gl.create_texture()?,
            size: (0, 0),
        })
    }

    unsafe fn resize(&mut self, gl: &glow::Context, size: (i32, i32), samples: i32) -> Result<(), String> {
        if self.size == size {
            return Ok(());
        }
        let (w, h) = size;
        let mut ok = true;
        let mut check = || ok &= gl.check_framebuffer_status(glow::FRAMEBUFFER) == glow::FRAMEBUFFER_COMPLETE;
        gl.bind_framebuffer(glow::FRAMEBUFFER, Some(self.msaa));
        for (rb, format, at) in [
            (self.buffers[0], glow::RGBA8, glow::COLOR_ATTACHMENT0),
            (self.buffers[1], glow::DEPTH_COMPONENT24, glow::DEPTH_ATTACHMENT),
        ] {
            gl.bind_renderbuffer(glow::RENDERBUFFER, Some(rb));
            gl.renderbuffer_storage_multisample(glow::RENDERBUFFER, samples, format, w, h);
            gl.framebuffer_renderbuffer(glow::FRAMEBUFFER, at, glow::RENDERBUFFER, Some(rb));
        }
        gl.bind_renderbuffer(glow::RENDERBUFFER, None);
        check();
        let colour = glow::COLOR_ATTACHMENT0;
        for (fb, t, format, layout, ty, at) in [
            (self.plain, self.image, glow::RGBA8, glow::RGBA, glow::UNSIGNED_BYTE, colour),
            (self.plain, self.depth, glow::DEPTH_COMPONENT24, glow::DEPTH_COMPONENT, glow::UNSIGNED_INT, glow::DEPTH_ATTACHMENT),
            (self.occlusion, self.ao, glow::R8, glow::RED, glow::UNSIGNED_BYTE, colour),
            (self.out, self.tex, glow::SRGB8_ALPHA8, glow::RGBA, glow::UNSIGNED_BYTE, colour),
        ] {
            gl.bind_texture(glow::TEXTURE_2D, Some(t));
            gl.tex_image_2d(glow::TEXTURE_2D, 0, format as i32, w, h, 0, layout, ty, glow::PixelUnpackData::Slice(None));
            let filter = if t == self.tex { glow::LINEAR } else { glow::NEAREST };
            for (k, v) in [
                (glow::TEXTURE_MIN_FILTER, filter),
                (glow::TEXTURE_MAG_FILTER, filter),
                (glow::TEXTURE_WRAP_S, glow::CLAMP_TO_EDGE),
                (glow::TEXTURE_WRAP_T, glow::CLAMP_TO_EDGE),
            ] {
                gl.tex_parameter_i32(glow::TEXTURE_2D, k, v as i32);
            }
            gl.bind_framebuffer(glow::FRAMEBUFFER, Some(fb));
            gl.framebuffer_texture_2d(glow::FRAMEBUFFER, at, glow::TEXTURE_2D, Some(t), 0);
            check();
        }
        gl.bind_texture(glow::TEXTURE_2D, None);
        gl.bind_framebuffer(glow::FRAMEBUFFER, None);
        self.size = if ok { size } else { (0, 0) };
        ok.then_some(()).ok_or_else(|| format!("the graphics card cannot make a {w} x {h} image"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zooming_keeps_the_point_under_the_cursor() {
        for persp in [false, true] {
            let mut c = Camera { rot: Camera::looking_along(Vec3::new(1.0, -2.0, 0.5), Vec3::Z), ..Default::default() };
            let n = Vec2::new(0.4, -0.7);
            let p = c.target + c.plane(n, 1.5);
            assert!((c.project(p, 1.5, persp, 20.0) - n).length() < 1e-4);
            c.zoom_at(3.0, n, 1.5, (0.1, 100.0));
            assert!((c.project(p, 1.5, persp, 20.0) - n).length() < 1e-4);
        }
    }

    #[test]
    fn view_along_an_axis() {
        let r = Camera::looking_along(Vec3::Z, Vec3::Y);
        assert!((r * Vec3::X - Vec3::X).length() < 1e-6 && (r * Vec3::Y - Vec3::Y).length() < 1e-6);
        assert!(Camera::looking_along(Vec3::Z, Vec3::Z).is_finite());
    }
}
