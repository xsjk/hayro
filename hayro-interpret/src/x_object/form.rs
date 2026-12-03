use super::xobject_oc;
use crate::context::Context;
use crate::device::Device;
use crate::{FillRule, interpret};
use hayro_syntax::content::TypedIter;
use hayro_syntax::object::Dict;
use hayro_syntax::object::Stream;
use hayro_syntax::object::dict::keys::*;
use hayro_syntax::page::Resources;
use kurbo::{Affine, Rect, Shape};

pub(crate) struct FormXObject<'a> {
    stream: Stream<'a>,
    pub(crate) matrix: Affine,
    pub(crate) bbox: [f32; 4],
    is_transparency_group: bool,
    isolated: bool,
    knockout: bool,
    pub(crate) resources: Option<Resources<'a>>,
}

impl<'a> FormXObject<'a> {
    pub(crate) fn new(stream: &Stream<'a>) -> Option<Self> {
        let dict = stream.dict();

        let resources = dict.get(RESOURCES).map(Resources::new);

        let matrix = Affine::new(
            dict.get::<[f64; 6]>(MATRIX)
                .unwrap_or([1.0, 0.0, 0.0, 1.0, 0.0, 0.0]),
        );
        let bbox = dict.get::<[f32; 4]>(BBOX)?;
        let group = dict.get::<Dict<'_>>(GROUP);
        let flag = |key| {
            group
                .as_ref()
                .and_then(|g| g.get::<bool>(key))
                .unwrap_or(false)
        };

        Some(Self {
            stream: stream.clone(),
            matrix,
            is_transparency_group: group.is_some(),
            isolated: flag(I),
            knockout: flag(K),
            bbox,
            resources,
        })
    }

    pub(crate) fn draw(
        &self,
        resources: &Resources<'a>,
        context: &mut Context<'a>,
        device: &mut impl Device<'a>,
        contents: Option<&[u8]>,
    ) {
        if !context.ocg_state.is_visible() || !context.begin_nested_interpretation() {
            return;
        }

        let has_oc = xobject_oc(self.stream.dict(), context);
        if context.ocg_state.is_visible() {
            self.draw_visible(resources, context, device, contents);
        }
        if has_oc {
            context.ocg_state.end_marked_content();
        }
        context.end_nested_interpretation();
    }

    fn draw_visible(
        &self,
        resources: &Resources<'a>,
        context: &mut Context<'a>,
        device: &mut impl Device<'a>,
        contents: Option<&[u8]>,
    ) {
        context.path_mut().truncate(0);
        let bounds = Rect::new(
            self.bbox[0] as f64,
            self.bbox[1] as f64,
            self.bbox[2] as f64,
            self.bbox[3] as f64,
        );
        let transform = context.ctm() * self.matrix;
        if device.can_cull_xobjects()
            && context.misses_clip(transform.transform_rect_bbox(bounds))
        {
            return;
        }

        let decoded;
        let bytes = if let Some(bytes) = contents {
            bytes
        } else {
            let Some(contents) = context.decode_form(&self.stream) else { return };
            decoded = contents;
            decoded.as_ref()
        };
        context.save_state();
        *context.ctm_mut() = transform;
        context.push_root_transform();

        if self.is_transparency_group {
            device.push_transparency_group(
                context.fill_paint().alpha,
                std::mem::take(&mut context.compositing_mut().soft_mask),
                std::mem::take(&mut context.compositing_mut().blend_mode),
                self.isolated,
                self.knockout,
            );

            context.fill_paint_mut().alpha = 1.0;
            context.stroke_paint_mut().alpha = 1.0;
        }

        context.push_clip_path(transform * bounds.to_path(0.1), FillRule::NonZero, device);

        interpret(
            TypedIter::new(bytes),
            self.resources.as_ref().unwrap_or(resources),
            context,
            device,
        );

        context.pop_root_transform();
        context.restore_state(device);

        if self.is_transparency_group {
            device.pop_transparency_group();
        }
    }
}
