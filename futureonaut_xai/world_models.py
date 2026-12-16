"""Action-conditioned linear dynamics learned from data, with finite-horizon planning."""
from itertools import product
import numpy as np
from .core import Trace


class LinearWorldModel:
    def fit(self, states, actions, next_states):
        s, a, ns = (np.asarray(x, dtype=float) for x in (states, actions, next_states))
        if any(x.ndim != 2 for x in (s,a,ns)) or s.shape != ns.shape or len(s) != len(a) or len(s)==0 or s.shape[1]==0 or a.shape[1]==0:
            raise ValueError('Expected nonempty states[N,d], actions[N,a], next_states[N,d]')
        self.state_dim, self.action_dim = s.shape[1], a.shape[1]
        X = np.column_stack((s, a, np.ones(len(s))))
        self.weights = np.linalg.lstsq(X, ns, rcond=None)[0]
        trace = Trace('linear_world_model_fit', dict(samples=len(s)))
        trace.emit('fit', state=dict(weights=self.weights), metrics=dict(train_mse=float(np.mean((X@self.weights-ns)**2))),
                   equation=r'\hat{s}_{t+1}=W[s_t;a_t;1]')
        return trace

    def predict(self, state, action):
        s, a = np.asarray(state, dtype=float), np.asarray(action, dtype=float)
        if s.shape != (self.state_dim,) or a.shape != (self.action_dim,):
            raise ValueError('State or action dimension mismatch')
        return np.r_[s, a, 1.] @ self.weights

    def imagine(self, initial_state, actions):
        state = np.asarray(initial_state, dtype=float).copy()
        trace = Trace('world_model_rollout')
        states = [state.copy()]
        for a in actions:
            next_state = self.predict(state, a)
            trace.emit('predicted_transition', state=dict(before=state, action=a, predicted=next_state),
                       explanation='This is a model prediction, not an observed environment transition.')
            states.append(next_state.copy())
            state = next_state
        return np.asarray(states), trace

    def plan(self, initial_state, action_set, *, horizon, reward, gamma=1.0, max_candidates=10000):
        actions = tuple(np.asarray(a, dtype=float) for a in action_set)
        if horizon < 1 or not actions or not 0 <= gamma <= 1 or len(actions)**horizon > max_candidates:
            raise ValueError('Invalid horizon, gamma or candidate count exceeds limit')
        trace = Trace('exhaustive_model_based_planning', dict(horizon=horizon,gamma=gamma))
        best_score, best = -np.inf, None
        for seq in product(actions, repeat=horizon):
            states, _ = self.imagine(initial_state, seq)
            score = float(sum(gamma**i*reward(states[i+1], a) for i,a in enumerate(seq)))
            trace.emit('candidate_rollout', state=dict(actions=seq, predicted_states=states), metrics=dict(predicted_return=score))
            if score > best_score:
                best_score, best = score, seq
        trace.emit('select_plan', state=dict(actions=best), metrics=dict(predicted_return=best_score))
        return best[0].copy(), trace
