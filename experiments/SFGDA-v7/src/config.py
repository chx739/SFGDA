"""Fixed V7 model contract. The inherited base is the V6 ordinary rank-22 model."""
from dataclasses import dataclass
from itertools import product


BASE_KEY = (9, 8, 1.0, 4.0)
ROLE_ORDER = ('girth3', 'girth4', 'girth5', 'girth6', 'long_cycle', 'bridge')
PARTITIONS = {
    'fine6': ((1,), (2,), (3,), (4,), (5,), (6,)),
    'coarse4': ((1, 2), (3, 4), (5,), (6,)),
}
DIRECT_WIDTH = {'counts_shares': 12, 'counts_shares_means': 1740, 'extra_global_18_groups': 9504}
CONTROLS = ('counts_shares', 'counts_shares_means', 'weighted_moments', 'global_center',
            'extra_global_18_groups', 'random_Q', 'variance_Q', 'full_I15')
SOURCE_AXES = (tuple(PARTITIONS), (0, 4, 16), (1, 2), (1, 4, 16), (0, .5), (0, .5))
NEIGHBORS = (5, 10, 15)
RAY_SCALES = (1, 2, 4)


@dataclass(frozen=True, slots=True)
class Config:
    """One predeclared source fit. Readout choices require no refit."""
    feature: str = 'gradient'
    bins: str = 'fine6'
    tau: int = 4
    rank_cap: int = 2
    lambda_R: int = 4
    direction_prop_weight: float = .5
    fit_prop_weight: float = .5
    neighbors: int = 10
    ray_scale: int = 2

    def __post_init__(self):
        if type(self.feature) is not str or self.feature not in ('gradient', *CONTROLS):
            raise ValueError('unknown structural feature')
        if type(self.bins) is not str or self.bins not in PARTITIONS:
            raise ValueError('unknown role partition')
        # Match the integer / half-weight representation of the registered JSON keys.
        for field, choices in zip(('tau', 'rank_cap', 'lambda_R', 'direction_prop_weight',
                                   'fit_prop_weight', 'neighbors', 'ray_scale'),
                                  (*SOURCE_AXES[1:], NEIGHBORS, RAY_SCALES), strict=True):
            value = getattr(self, field)
            if type(value) not in (int, float) or value not in choices:
                raise ValueError(f'unregistered {field}')
            object.__setattr__(self, field, choices[choices.index(value)])
        default_source = (self.bins, self.tau, self.rank_cap, self.lambda_R,
                          self.direction_prop_weight, self.fit_prop_weight) == ('fine6', 4, 2, 4, .5, .5)
        default_graph = (self.neighbors, self.ray_scale) == (10, 2)
        if self.feature != 'gradient' and not (default_source and default_graph):
            raise ValueError('feature control requires the default source and graph')
        if not default_graph and not default_source:
            raise ValueError('graph sensitivity requires the default source')

    def dimensions(self):
        """Rows and columns of H for this feature, before the projection Q."""
        if self.feature in DIRECT_WIDTH:
            return 1, DIRECT_WIDTH[self.feature]
        if self.feature == 'weighted_moments' or self.bins == 'coarse4':
            return 6, 4752
        return 15, 4752


def source_configs():
    """Enumerate each of the 144 core, eight feature and eight graph fits once."""
    for values in product(*SOURCE_AXES):
        yield Config('gradient', *values)
    for feature in CONTROLS:
        yield Config(feature=feature)
    for k, scale in product(NEIGHBORS, RAY_SCALES):
        if (k, scale) != (10, 2):
            yield Config(neighbors=k, ray_scale=scale)
