//! A small line of the day's readings, as on the Gyms overview's cards.

use chrono::{DateTime, Utc};
use iced::{
    Color, Point, Rectangle, Renderer, Size, Theme, mouse,
    widget::canvas::{self, Frame, Path, Stroke},
};

/// Readings over a time span, drawn as one line on 0–100 %.
pub struct Sparkline {
    /// Sorted by time.
    pub points: Vec<(DateTime<Utc>, f64)>,
    /// The span the width covers.
    pub span: (DateTime<Utc>, DateTime<Utc>),
    pub color: Color,
}

/// `points` placed in a box of `size`: the span across, 0–100 % from the
/// bottom up. Nothing for an empty span.
pub fn sparkline_points(
    points: &[(DateTime<Utc>, f64)],
    (start, end): (DateTime<Utc>, DateTime<Utc>),
    size: Size,
) -> Vec<Point> {
    let span = (end - start).num_seconds();
    if span <= 0 {
        return Vec::new();
    }
    #[allow(clippy::cast_precision_loss)] // seconds within a day
    let span = span as f32;
    points
        .iter()
        .map(|(at, value)| {
            #[allow(clippy::cast_precision_loss)] // seconds within a day
            let x = (*at - start).num_seconds() as f32 / span * size.width;
            #[allow(clippy::cast_possible_truncation)] // a percentage
            let y = (1.0 - (value.clamp(0.0, 100.0) / 100.0) as f32) * size.height;
            Point::new(x, y)
        })
        .collect()
}

impl<Message> canvas::Program<Message> for Sparkline {
    type State = ();

    fn draw(
        &self,
        (): &Self::State,
        renderer: &Renderer,
        _: &Theme,
        bounds: Rectangle,
        _: mouse::Cursor,
    ) -> Vec<canvas::Geometry> {
        let mut frame = Frame::new(renderer, bounds.size());
        let placed = sparkline_points(&self.points, self.span, bounds.size());
        if placed.len() > 1 {
            let line = Path::new(|path| {
                let mut points = placed.iter();
                if let Some(first) = points.next() {
                    path.move_to(*first);
                }
                for point in points {
                    path.line_to(*point);
                }
            });
            frame.stroke(
                &line,
                Stroke::default().with_color(self.color).with_width(1.5),
            );
        }
        vec![frame.into_geometry()]
    }
}

#[cfg(test)]
mod tests {
    use anyhow::{Context, Result};
    use chrono::{TimeDelta, TimeZone, Utc};

    use super::*;

    #[test]
    fn test_sparkline_points_span_the_box() -> Result<()> {
        let start = Utc
            .with_ymd_and_hms(2024, 6, 17, 6, 0, 0)
            .single()
            .context("time")?;
        let end = start + TimeDelta::hours(2);
        let points = [
            (start, 0.0),
            (start + TimeDelta::hours(1), 50.0),
            (end, 100.0),
        ];
        let size = Size::new(200.0, 40.0);
        let placed = sparkline_points(&points, (start, end), size);
        assert_eq!(
            placed,
            [
                Point::new(0.0, 40.0),
                Point::new(100.0, 20.0),
                Point::new(200.0, 0.0)
            ]
        );
        // Values outside 0–100 stay inside the box; an empty span draws
        // nothing.
        let clamped = sparkline_points(&[(start, 120.0)], (start, end), size);
        assert_eq!(clamped, [Point::new(0.0, 0.0)]);
        assert_eq!(sparkline_points(&points, (end, start), size), []);
        Ok(())
    }
}
