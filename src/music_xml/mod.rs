//! homr/music_xml: tokens -> MusicXML. The builder lays the tokens of each part out into
//! the model, the passes complete it (voices, ties, accidentals, stems, beams, tuplets),
//! and the writer writes the XML. crate::musicxml has the entry points
//! (music_xml_generator.py). homr's reader (MusicXML -> model), which only its training
//! uses, isn't ported.
pub mod accidentals;
pub mod builder;
pub mod mapping;
pub mod model;
pub mod passes;
pub mod tokens;
pub mod tuplets;
pub mod writer;
