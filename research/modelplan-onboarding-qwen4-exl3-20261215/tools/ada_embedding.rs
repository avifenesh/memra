//! Decode eight 6-bit rings per row using the native CPU codec.
//! Stdin: one 8x256 FP16 sign plane then packed rows. Stdout: F32 rows.
use memra_quant::{
    dequant::fp16_to_f32,
    exl3::{butterfly, decode_embedding_ring},
};
use std::io::{self, Read, Write};

fn main() -> io::Result<()> {
    let mut input = io::stdin().lock();
    let mut output = io::BufWriter::new(io::stdout().lock());
    let mut signs = [0u8; 4096];
    input.read_exact(&mut signs)?;
    let signs: Vec<_> = signs
        .chunks_exact(2)
        .map(|s| fp16_to_f32(u16::from_le_bytes([s[0], s[1]])))
        .collect();
    assert!(signs.iter().all(|x| x.abs() == 1.));
    let mut packed = [0u8; 8 * 194];
    let mut decoded = [0f32; 256];
    while input.read(&mut packed[..1])? != 0 {
        input.read_exact(&mut packed[1..])?;
        for (ring, sign) in packed.chunks_exact(194).zip(signs.chunks_exact(256)) {
            decode_embedding_ring(ring, 6, &mut decoded).unwrap();
            butterfly(&mut decoded);
            for (x, s) in decoded.iter().zip(sign) {
                output.write_all(&(x * (s / 16.)).to_le_bytes())?;
            }
        }
    }
    output.flush()
}
