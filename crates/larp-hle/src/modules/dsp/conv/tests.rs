use super::*;

fn next_sample(state: &mut u32) -> f32 {
    *state ^= *state << 13;
    *state ^= *state >> 17;
    *state ^= *state << 5;
    (*state as i32 as f32) / (i32::MAX as f32)
}

fn response(partitions: usize) -> Vec<f32> {
    let mut seed = 0xcafe_f00d;
    (0..partitions * PARTITION_WORDS).map(|_| next_sample(&mut seed) * 0.15).collect()
}

#[test]
fn dsp_real_fft_matches_complex_reference_and_preserves_tail() {
    let mut impulse = response(7);
    impulse.extend([0.0; PARTITION_WORDS]);
    impulse[7 * PARTITION_WORDS] = f32::from_bits(MARKER);
    let mut old = reference::Convolver::new(&impulse).unwrap();
    let mut scalar = Convolver::with_mac(&impulse, Spectrum::add_product).unwrap();
    let mut runtime = Convolver::new(&impulse).unwrap();
    assert_eq!(scalar.ir.len(), 7);

    let mut seed = 0x5123_449a;
    let (mut expected, mut plain, mut dispatched) = ([0.0; BLOCK], [0.0; BLOCK], [0.0; BLOCK]);
    let mut max_error = 0.0f32;
    for block in 0..31 {
        let signal = match block {
            0 | 1 | 15 | 18 => std::array::from_fn(|_| next_sample(&mut seed)),
            16 => std::array::from_fn(|i| if i == BLOCK - 1 { 0.75 } else { 0.0 }),
            _ => [0.0; BLOCK],
        };
        let gains = if block % 2 == 0 { [0.25, 1.0] } else { [1.0, -0.5] };
        old.process(&signal, gains, &mut expected);
        scalar.process(&signal, gains, &mut plain);
        runtime.process(&signal, gains, &mut dispatched);
        assert!(plain.iter().zip(dispatched).all(|(&x, y)| x.to_bits() == y.to_bits()));
        for (&x, y) in expected.iter().zip(dispatched) {
            max_error = max_error.max((x - y).abs());
            assert!((x - y).abs() <= 6e-6 * x.abs().max(1.0), "block {block}: {x} vs {y}");
        }
        if block == 7 {
            assert!(dispatched.iter().any(|&x| x != 0.0), "last reverb partition");
        }
        if matches!(block, 8..=14 | 25..=30) {
            assert!(dispatched.iter().all(|&x| x == 0.0), "tail drained at block {block}");
        }
    }
    println!("DSP maximum absolute reference error {max_error:.9}");
}

#[test]
fn dsp_zero_skip_preserves_ieee_non_finite_cases() {
    let signal = [0.0; BLOCK];
    let mut output = [0.0; BLOCK];
    let mut ir = response(1);
    ir[0] = f32::INFINITY;
    let mut effect = Convolver::new(&ir).unwrap();
    let mut old = reference::Convolver::new(&ir).unwrap();
    let mut expected = [0.0; BLOCK];
    assert!(!effect.can_skip);
    old.process(&signal, [1.0; 2], &mut expected);
    effect.process(&signal, [1.0; 2], &mut output);
    assert!(expected.iter().zip(output).all(|(x, y)| x.is_nan() && y.is_nan()));
    let mut finite = Convolver::new(&response(2)).unwrap();
    finite.process(&signal, [f32::INFINITY, 0.0], &mut output);
    assert!(output.iter().all(|x| x.is_nan()));
}
