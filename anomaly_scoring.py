"""
Dual-stream anomaly scoring skeleton.
"""


class DualStreamAnomalyScorer:
    def fuse(self, temporal_score, spatial_score):
        """
        Fuse temporal and spatial anomaly evidence.

        The exact score normalization and weighting strategy are omitted from
        the public skeleton because they may depend on dataset-level settings.
        """
        temporal_score = align_score_scale(temporal_score)
        spatial_score = align_score_scale(spatial_score)
        return combine_scores(temporal_score, spatial_score)


def compute_event_anomaly_score(model, event, temporal_index):
    src, dst, t, edge_feature = event

    temporal_score = model.temporal_stream.deviation_score(src, dst, t, model.memory)
    spatial_score = model.spatial_stream.deviation_score(src, dst, t, temporal_index, model.memory)

    return model.scorer.fuse(temporal_score, spatial_score)


def evaluate_event_ranking(model, event_stream, temporal_index):
    """
    Compute anomaly scores for events in chronological order.
    Evaluation metric details are intentionally not expanded here.
    """
    scores = []
    for event in event_stream:
        scores.append(compute_event_anomaly_score(model, event, temporal_index))
    return scores


def align_score_scale(score):
    raise NotImplementedError


def combine_scores(temporal_score, spatial_score):
    raise NotImplementedError
