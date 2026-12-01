use super::Prop;
use crate::generator::{Grammar, Samplable};
use crate::utils;

/// Grammar for random propositional terms.
impl Samplable for Prop {
    fn grammar(leaf_symbols: Option<Vec<Self>>) -> Grammar<Self> {
        Grammar::new(
            vec![
                leaf_symbols.unwrap_or_else(default_symbols),
                vec![Prop::Not(utils::id0())],
                vec![
                    Prop::And([utils::id0(), utils::id0()]),
                    Prop::Or([utils::id0(), utils::id0()]),
                    Prop::Implies([utils::id0(), utils::id0()]),
                ],
            ],
            Vec::new(),
            Vec::new(),
        )
    }
}

fn default_symbols() -> Vec<Prop> {
    const DEFAULT_VAR_COUNT: usize = 20;

    (0..DEFAULT_VAR_COUNT)
        .map(|i| Prop::Symbol(format!("x{i}").into()))
        .collect()
}

#[cfg(test)]
mod tests {
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    use super::*;
    use crate::generator::{SizeUniformSampler, test_helpers};

    #[test]
    fn samples_have_exactly_the_target_size() {
        test_helpers::assert_samples_have_target_size::<Prop>(&[1, 2, 5, 10, 15, 30]);
    }

    #[test]
    fn sampling_is_diverse() {
        test_helpers::assert_sampling_is_diverse::<Prop>();
    }

    #[test]
    fn all_operators_are_reachable() {
        test_helpers::assert_all_operators_reachable::<Prop>(&["&", "~", "|", "->"]);
    }

    #[test]
    fn size_one_is_always_a_leaf() {
        let sampler = SizeUniformSampler::<Prop>::new(1, None);
        let mut rng = ChaCha8Rng::seed_from_u64(3);
        for expr in sampler.sample_many(&mut rng, 20) {
            assert!(matches!(expr[expr.root()], Prop::Symbol(_)), "{expr}");
        }
    }

    #[test]
    fn custom_leaf_pool_is_respected() {
        let leaves = vec![Prop::Symbol("a".into()), Prop::Symbol("b".into())];
        let sampler = SizeUniformSampler::<Prop>::new(7, Some(leaves));
        let mut rng = ChaCha8Rng::seed_from_u64(17);
        for expr in sampler.sample_many(&mut rng, 50) {
            let s = expr.to_string();
            assert!(!s.contains("x0"), "unexpected default symbol in {s}");
        }
    }
}
