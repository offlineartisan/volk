use gedk::prelude::*;

pub struct VolkDashboard {
    pub backend: &'static str,
    pub dot_blocks: usize,
    pub dot_len: usize,
    pub vec_len: usize,
}

impl Default for VolkDashboard {
    fn default() -> Self {
        Self {
            backend: "rust",
            dot_blocks: 256,
            dot_len: 64,
            vec_len: 16_384,
        }
    }
}

impl Render for VolkDashboard {
    fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
        div().flex().flex_col().child(format!(
            "volk [{}] dot({}x{}) vec(n={})",
            self.backend, self.dot_blocks, self.dot_len, self.vec_len
        ))
    }
}
