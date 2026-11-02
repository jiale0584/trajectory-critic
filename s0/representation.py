"""A fixed 6144-token state block plus an independently reserved 2048 action block."""
from dataclasses import dataclass

from .contract import ContractError, FrozenAction, canonical, clean_message, digest


@dataclass(frozen=True)
class Representation:
    input_ids: tuple
    attention_mask: tuple
    state_ids: tuple
    state_mask: tuple
    state_original_tokens: int
    state_text_hash: str
    treatment: str


def encode(visible_state, action, tokenizer, *, state_capacity=6144, action_capacity=2048,
           pad_id=151643, state_only=False):
    if state_capacity < 32 or action_capacity < 1:
        raise ContractError('invalid fixed input allocation')
    state_text = 'S0 state and initial budget (no future feedback):\n' + canonical(visible_state)
    state = tokenizer.encode(state_text, add_special_tokens=False)
    original = len(state)
    marker = tokenizer.encode('\n[omitted by fixed STATE capacity]\n', add_special_tokens=False)
    if len(state) > state_capacity:
        if len(marker) >= state_capacity:
            raise ContractError('state capacity smaller than omission marker')
        head = (state_capacity - len(marker)) // 4
        tail = state_capacity - len(marker) - head
        state = state[:head] + marker + state[-tail:]
    state_mask = [1] * len(state) + [0] * (state_capacity - len(state))
    state = state + [pad_id] * (state_capacity - len(state))
    if state_only:
        # Never inspect action length, IDs, content or mask when action-blind.
        action_ids = []
        treatment = 'state_only'
    else:
        if not isinstance(action, FrozenAction):
            raise ContractError('full-action input needs a validated frozen action')
        action_text = '\nS0 candidate:\n' + canonical({'mode': action.mode, 'message': clean_message(action.message)})
        action_ids = tokenizer.encode(action_text, add_special_tokens=False)
        if len(action_ids) > action_capacity:
            raise ContractError('candidate exceeds fixed action region; never silently truncate')
        treatment = action.mode
    action_mask = [1] * len(action_ids) + [0] * (action_capacity - len(action_ids))
    action_ids += [pad_id] * (action_capacity - len(action_ids))
    return Representation(tuple(state + action_ids), tuple(state_mask + action_mask),
        tuple(state), tuple(state_mask), original, digest(state_text), treatment)
