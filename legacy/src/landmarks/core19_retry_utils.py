from __future__ import annotations

from dataclasses import dataclass


MAX_RETRY_ATTEMPTS = 2


@dataclass
class RetryDecision:
    should_retry: bool
    final_status: str
    retry_count: int


def decide_retry(current_status: str, retry_count: int) -> RetryDecision:
    if current_status != "retry":
        return RetryDecision(False, current_status, retry_count)
    if retry_count >= MAX_RETRY_ATTEMPTS:
        return RetryDecision(False, "failure", retry_count)
    return RetryDecision(True, "retry", retry_count + 1)
