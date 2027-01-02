//! Blanket implementations connecting `poulpy-core` traits to the matching
//! backend family impl traits on [`poulpy_hal::layouts::Module`].
//!
//! Delegates forward the safe public traits to backend extension points.
//! Reference and derived implementations own component noise metadata updates.

mod automorphism;
mod ci_conversion;
mod ci_weighted;
mod conversion;
mod decompression;
mod decryption;
mod direct_linear;
mod encryption;
mod external_product;
mod factored_evaluation;
mod keyswitch_batch;
mod keyswitching;
mod linear_transformation;
mod operations;
mod preparation;
mod secret;
