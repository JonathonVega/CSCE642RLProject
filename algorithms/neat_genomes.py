"""NEAT variants with explicit output-node activation rules."""
import neat


class LinearOutputGenome(neat.DefaultGenome):
    """Unbounded action scores; newly evolved hidden nodes retain tanh."""

    def configure_new(self, config):
        super().configure_new(config)
        self._set_outputs(config)

    def configure_crossover(self, genome1, genome2, config):
        super().configure_crossover(genome1, genome2, config)
        self._set_outputs(config)

    def mutate(self, config):
        super().mutate(config)
        self._set_outputs(config)

    def _set_outputs(self, config):
        for key in config.output_keys:
            self.nodes[key].activation = 'identity'
