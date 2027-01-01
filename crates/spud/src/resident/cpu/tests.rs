use super::*;
use spud_reference::{Gemv, Scalar};
#[test]
fn pack_only_formats_consuming_quantized_rows() {
    for enc in [
        Encoding::Q5_K,
        Encoding::Q6_K,
        Encoding::Q8_0,
        Encoding::Q8_K,
        Encoding::IQ3_S,
    ] {
        assert!(!uses_q8(enc));
    }
    assert!(uses_q8(Q4_K) && uses_q8(IQ4_XS));
}
#[test]
fn host_expert_projection() -> Result<()> {
    use Encoding::{Q5_K, Q6_K, Q8_0, Q8_K};
    for enc in [IQ4_XS, Q4_K, Q5_K, Q6_K, Q8_0, Q8_K, Encoding::IQ3_S] {
        let (elements, size) = enc.block();
        let mut data = vec![0; size * (512 / elements) * 35];
        for (i, b) in data.chunks_exact_mut(size).enumerate() {
            for (j, v) in b.iter_mut().enumerate() {
                *v = (i * 41 + j * 17) as u8;
            }
            b[1] = 0x24;
            match enc {
                Q4_K | Q5_K => b[3] = 0x30,
                Q6_K => b[209] = 0x20,
                Q8_K => b[..4].copy_from_slice(&(-0.125f32).to_le_bytes()),
                _ => (),
            }
        }
        let x: Vec<_> = (0..512).map(|i| (i % 29) as f32 - 14.).collect();
        let mut expected = [0.; 35];
        Scalar.gemv(enc, &data, &x, &mut expected)?;
        let mut got = [0.; 35];
        Matrix {
            overflow: None,
            first: 17,
            data: data.into(),
            encoding: enc,
        }
        .project(17, &x, None, &mut got)?;
        assert!(crate::relative(&expected, &got) < 1e-5);
    }
    Ok(())
}

#[test]
fn every_encoding_matches_reference_blocks() -> Result<()> {
    use crate::resident::operators::tests::formats::{FORMATS, fixture};
    let x: Vec<_> = (0..512)
        .map(|i| ((i * 37 % 217) as f32 - 104.) / 109.)
        .collect();
    let packed = q8::pack::<2>(&x)?;
    for enc in FORMATS {
        let (data, values) = fixture(enc, 512, 48)?;
        let expected: Vec<_> = values
            .as_chunks::<512>()
            .0
            .iter()
            .map(|row| {
                row.iter()
                    .zip(&x)
                    .map(|(&a, &b)| f64::from(a) * f64::from(b))
                    .sum::<f64>() as f32
            })
            .collect();
        let matrix = Matrix {
            overflow: None,
            first: 5,
            data: data.into(),
            encoding: enc,
        };
        // Expert 6 is the second one of the host slab.
        let mut got = [0.; 24];
        matrix.project(6, &x, None, &mut got)?;
        assert!(crate::relative(&expected[24..], &got) < 1e-5, "{enc:?}");
        if uses_q8(enc) {
            matrix.project(6, &x, Some(&packed), &mut got)?;
            assert!(crate::relative(&expected[24..], &got) < 1e-2, "{enc:?}");
        }
    }
    Ok(())
}
