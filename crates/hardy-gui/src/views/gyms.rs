//! The Gyms overview: a card per gym; clicking one shows that gym.

use hardy_core::GymId;
use iced::{
    Alignment, Border, Element, Length,
    widget::{Canvas, Space, button, column, container, row, text},
};

use crate::{
    app::Message,
    freshness::Freshness,
    gym_cards::GymCard,
    style::{self, OccupancyLevel},
    widgets::sparkline::Sparkline,
};

/// Cards per row.
const COLUMNS: usize = 3;
const SPARKLINE_HEIGHT: f32 = 44.0;

/// What the overview shows.
pub(crate) struct GymsProps {
    pub(crate) cards: Vec<GymCard>,
    /// The gym the other views show.
    pub(crate) selected: GymId,
    pub(crate) low_threshold: f64,
    pub(crate) high_threshold: f64,
}

/// The overview.
pub(crate) fn view<'a>(props: &GymsProps) -> Element<'a, Message> {
    let mut grid = column![].spacing(style::SPACE_L);
    for chunk in props.cards.chunks(COLUMNS) {
        let mut line = row![].spacing(style::SPACE_L);
        for card in chunk {
            line = line.push(gym_card(card, props));
        }
        for _ in chunk.len()..COLUMNS {
            line = line.push(Space::new().width(Length::FillPortion(1)));
        }
        grid = grid.push(line);
    }
    column![
        text("Pick a gym to see its details.")
            .size(style::TEXT_BODY)
            .color(style::TEXT_SECONDARY),
        grid,
    ]
    .spacing(style::SPACE_L)
    .into()
}

fn gym_card<'a>(card: &GymCard, props: &GymsProps) -> Element<'a, Message> {
    let level = card
        .occupancy
        .map(|p| OccupancyLevel::from_percentage(p, props.low_threshold, props.high_threshold));
    let (value, value_color, level_label) = match (card.occupancy, level) {
        (Some(p), Some(level)) => (format!("{p:.0}%"), level.color(), level.label()),
        _ => ("—".to_string(), style::TEXT_TERTIARY, ""),
    };
    let note = match card.freshness {
        Freshness::Live => None,
        Freshness::Stale(_) => Some("No new readings"),
        Freshness::Missing => Some("No readings yet"),
    };
    let selected = card.id == props.selected;

    let header = row![
        text(card.name.clone())
            .size(style::TEXT_HEADING)
            .color(style::TEXT_PRIMARY),
        Space::new().width(Length::Fill),
        text(if selected { "selected" } else { "" })
            .size(style::TEXT_CAPTION)
            .color(style::ACCENT),
    ]
    .align_y(Alignment::Center);
    let reading = row![
        text(value).size(style::TEXT_DISPLAY).color(value_color),
        column![
            text(level_label).size(style::TEXT_BODY).color(value_color),
            text(note.unwrap_or(""))
                .size(style::TEXT_CAPTION)
                .color(style::WARNING),
        ]
        .spacing(2),
    ]
    .spacing(style::SPACE_M)
    .align_y(Alignment::Center);
    let line: Element<'a, Message> = if card.today.len() > 1 {
        Canvas::new(Sparkline {
            points: card.today.clone(),
            span: card.span,
            color: level.map_or(style::ACCENT, OccupancyLevel::color),
        })
        .width(Length::Fill)
        .height(SPARKLINE_HEIGHT)
        .into()
    } else {
        Space::new().height(SPARKLINE_HEIGHT).into()
    };

    let body = column![
        header,
        text(card.opening.clone())
            .size(style::TEXT_CAPTION)
            .color(style::TEXT_SECONDARY),
        reading,
        line,
    ]
    .spacing(style::SPACE_S);

    let border = if selected {
        style::ACCENT
    } else {
        style::BORDER
    };
    button(container(body).padding(style::CARD_PADDING))
        .width(Length::FillPortion(1))
        .padding(0)
        .on_press(Message::GymSelected(card.id))
        .style(move |_, status| button::Style {
            background: Some(
                if matches!(status, button::Status::Hovered | button::Status::Pressed) {
                    style::BG_ELEVATED
                } else {
                    style::BG_CARD
                }
                .into(),
            ),
            border: Border {
                color: border,
                width: 1.0,
                radius: style::RADIUS_CARD.into(),
            },
            text_color: style::TEXT_PRIMARY,
            ..Default::default()
        })
        .into()
}
