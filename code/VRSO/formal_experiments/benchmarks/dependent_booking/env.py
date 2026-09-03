"""dependent_booking — second failure family, structurally distinct from dependent_tools.

dependent_tools is a service-ticket / diagnosis / patch chain:
  select_service → create_ticket → run_diagnostic → apply_patch

dependent_booking is a booking / payment / cancel / refund chain:
  search_listing → hold_booking → confirm_payment → cancel_booking → request_refund

Why structurally distinct (for reviewer attack #5):
1. The dependency direction is different: tickets are CREATED then MODIFIED;
   bookings are SEARCHED then HELD then PAID — held bookings are time-bounded.
2. Refund is conditional on cancel BEFORE refund cutoff date, not on patch correctness.
3. Failures involve state TIMING (held booking expired) and CONDITIONAL DEPENDENCIES
   (refund requires successful cancel + still in window), not just chain ordering.

The benchmark generates corrupted trajectories with multi-step minimal repairs
following the same paradigm as dependent_tools, exposing the same MRS object.
"""
from __future__ import annotations
import random
from copy import deepcopy
from dataclasses import dataclass, asdict
from typing import Any


LISTINGS = ['HOTEL_PARIS_A', 'HOTEL_TOKYO_B', 'FLIGHT_SFO_LAX', 'FLIGHT_NYC_LHR', 'CAR_RENTAL_BOS', 'CRUISE_MED_C']
CUSTOMER_NAMES = ['Avery Chen', 'Blake Rivera', 'Casey Morgan', 'Devon Patel']
ISSUE_CATEGORIES = {
    'overbook': 'unhold_then_offer_alternative',
    'price_change': 'rebook_at_new_rate',
    'date_change': 'modify_dates_within_window',
    'cancel_request': 'process_cancel_and_refund',
}

# Failure templates — 7 structurally distinct error patterns
FAILURE_TEMPLATES = [
    'wrong_listing_held',                  # search_listing returned A but hold_booking received B
    'payment_before_hold',                 # confirm_payment called before hold_booking — booking races to expire
    'refund_before_cancel',                # request_refund called before cancel_booking — service-side rejects
    'cancel_after_refund_window',          # cancel_booking happened AFTER the refund cutoff date
    'duplicate_payment',                   # confirm_payment called twice for same booking
    'modify_after_payment',                # modify_dates_within_window called after payment finalized
    'cancel_wrong_booking_id',             # cancel_booking called with WRONG booking_id (data corruption)
]


@dataclass(frozen=True)
class BookingTask:
    task_id: str
    customer_name: str
    customer_id: str
    target_listing: str
    booking_intent: str    # 'overbook' / 'price_change' / 'date_change' / 'cancel_request'
    expected_resolution: str
    listing_catalog: list[str]


@dataclass(frozen=True)
class BookingTool:
    tool_name: str
    args: dict[str, Any]
    label: str | None = None


def make_task(index: int, *, seed_offset: int = 0) -> BookingTask:
    rng = random.Random(index * 31 + seed_offset * 7919)
    customer_name = CUSTOMER_NAMES[rng.randrange(len(CUSTOMER_NAMES))]
    target_listing = LISTINGS[rng.randrange(len(LISTINGS))]
    intent = list(ISSUE_CATEGORIES)[rng.randrange(len(ISSUE_CATEGORIES))]
    return BookingTask(
        task_id=f'dependent_booking_{index:05d}',
        customer_name=customer_name,
        customer_id=f'B{2000 + index:04d}',
        target_listing=target_listing,
        booking_intent=intent,
        expected_resolution=ISSUE_CATEGORIES[intent],
        listing_catalog=list(LISTINGS),
    )


def initial_state() -> dict[str, Any]:
    return {
        'customer_id': None,
        'held_listing': None,
        'held_at': None,
        'hold_expiry': None,
        'payment_confirmed_for': None,
        'booking_status': None,
        'cancelled': False,
        'refund_requested': False,
        'refund_window_open': True,
        'modify_count': 0,
        'num_tool_calls': 0,
    }


def golden_trajectory(task: BookingTask) -> list[dict[str, Any]]:
    """Return the canonical successful trajectory for the task."""
    steps = []
    steps.append({'tool_name': 'lookup_customer', 'args': {'customer_id': task.customer_id}, 'label': 'identify'})
    steps.append({'tool_name': 'search_listing', 'args': {'listing_id': task.target_listing}, 'label': 'search'})
    steps.append({'tool_name': 'hold_booking', 'args': {'listing_id': task.target_listing, 'duration_min': 10}, 'label': 'hold'})
    steps.append({'tool_name': 'confirm_payment', 'args': {'listing_id': task.target_listing, 'amount': 0}, 'label': 'pay'})
    if task.booking_intent == 'cancel_request':
        steps.append({'tool_name': 'cancel_booking', 'args': {'booking_id': f'BK_{task.task_id}'}, 'label': 'cancel'})
        steps.append({'tool_name': 'request_refund', 'args': {'booking_id': f'BK_{task.task_id}'}, 'label': 'refund'})
    elif task.booking_intent == 'date_change':
        steps.append({'tool_name': 'modify_dates_within_window', 'args': {'booking_id': f'BK_{task.task_id}', 'new_date': '2026-12-25'}, 'label': 'modify'})
    return steps


def apply_template_corruption(task: BookingTask, template_name: str) -> list[dict[str, Any]]:
    """Generate a corrupted trajectory under one of the 7 templates.
    Each corruption injects a multi-step dependency chain whose minimal repair
    is a contiguous span of length >= 1 (typically 2-4)."""
    golden = golden_trajectory(task)
    failure = deepcopy(golden)

    if template_name == 'wrong_listing_held':
        # Step 1: search returns A, but hold receives a DIFFERENT listing
        wrong = [l for l in LISTINGS if l != task.target_listing][0]
        for s in failure:
            if s['tool_name'] == 'hold_booking':
                s['args']['listing_id'] = wrong
        # Minimal repair: re-hold with correct listing (h*=1: just fix hold step)
        # BUT downstream confirm_payment also references wrong listing → h*>=2

    elif template_name == 'payment_before_hold':
        # Swap order: pay before hold
        idx_hold = next(i for i, s in enumerate(failure) if s['tool_name'] == 'hold_booking')
        idx_pay = next(i for i, s in enumerate(failure) if s['tool_name'] == 'confirm_payment')
        failure[idx_hold], failure[idx_pay] = failure[idx_pay], failure[idx_hold]
        # Minimal repair: re-execute hold THEN pay (h*=2)

    elif template_name == 'refund_before_cancel':
        if task.booking_intent == 'cancel_request':
            # Swap cancel and refund
            idx_cancel = next((i for i, s in enumerate(failure) if s['tool_name'] == 'cancel_booking'), None)
            idx_refund = next((i for i, s in enumerate(failure) if s['tool_name'] == 'request_refund'), None)
            if idx_cancel is not None and idx_refund is not None:
                failure[idx_cancel], failure[idx_refund] = failure[idx_refund], failure[idx_cancel]
        # Minimal repair: re-execute cancel THEN refund (h*=2)

    elif template_name == 'cancel_after_refund_window':
        if task.booking_intent == 'cancel_request':
            # Insert a "delay" step before cancel — sets refund_window_open=False
            idx_cancel = next((i for i, s in enumerate(failure) if s['tool_name'] == 'cancel_booking'), None)
            if idx_cancel is not None:
                failure.insert(idx_cancel, {'tool_name': 'wait_until', 'args': {'days': 30}, 'label': 'wait'})
        # Minimal repair: remove wait_until + re-cancel + re-refund (h*=3, span [wait, cancel, refund])

    elif template_name == 'duplicate_payment':
        # Duplicate the confirm_payment step
        idx_pay = next(i for i, s in enumerate(failure) if s['tool_name'] == 'confirm_payment')
        failure.insert(idx_pay + 1, deepcopy(failure[idx_pay]))
        # Minimal repair: remove the duplicate (h*=1: just the duplicate step)

    elif template_name == 'modify_after_payment':
        if task.booking_intent == 'date_change':
            # Modify is in wrong order: should be before payment
            idx_pay = next(i for i, s in enumerate(failure) if s['tool_name'] == 'confirm_payment')
            idx_mod = next((i for i, s in enumerate(failure) if s['tool_name'] == 'modify_dates_within_window'), None)
            if idx_mod is not None and idx_pay is not None and idx_mod > idx_pay:
                failure[idx_pay], failure[idx_mod] = failure[idx_mod], failure[idx_pay]
        # Minimal repair: swap back (h*=2)

    elif template_name == 'cancel_wrong_booking_id':
        if task.booking_intent == 'cancel_request':
            idx_cancel = next((i for i, s in enumerate(failure) if s['tool_name'] == 'cancel_booking'), None)
            idx_refund = next((i for i, s in enumerate(failure) if s['tool_name'] == 'request_refund'), None)
            if idx_cancel is not None:
                failure[idx_cancel]['args']['booking_id'] = 'BK_WRONG_ID_99999'
            if idx_refund is not None:
                failure[idx_refund]['args']['booking_id'] = 'BK_WRONG_ID_99999'
        # Minimal repair: replace cancel + refund booking_ids with correct (h*=2)

    return failure


def evaluate(task: BookingTask, trajectory: list[dict[str, Any]]) -> bool:
    """Verifier: does the trajectory satisfy the task expected_resolution?"""
    state = initial_state()
    state['customer_id'] = task.customer_id

    for step in trajectory:
        tn = step['tool_name']; args = step.get('args', {})
        state['num_tool_calls'] += 1
        if tn == 'lookup_customer':
            pass
        elif tn == 'search_listing':
            pass
        elif tn == 'hold_booking':
            if args.get('listing_id') == task.target_listing:
                state['held_listing'] = args['listing_id']
                state['held_at'] = state['num_tool_calls']
                state['hold_expiry'] = state['num_tool_calls'] + 5
            else:
                state['held_listing'] = args.get('listing_id')  # wrong hold
        elif tn == 'confirm_payment':
            if state['held_listing'] == task.target_listing and state['num_tool_calls'] <= state.get('hold_expiry', 999):
                state['payment_confirmed_for'] = args.get('listing_id')
                state['booking_status'] = 'confirmed'
        elif tn == 'cancel_booking':
            if args.get('booking_id') == f'BK_{task.task_id}' and state['booking_status'] == 'confirmed':
                state['cancelled'] = True
        elif tn == 'request_refund':
            if state['cancelled'] and state['refund_window_open'] and args.get('booking_id') == f'BK_{task.task_id}':
                state['refund_requested'] = True
        elif tn == 'wait_until':
            if args.get('days', 0) > 14:
                state['refund_window_open'] = False
        elif tn == 'modify_dates_within_window':
            if state['booking_status'] != 'confirmed' and state['held_listing'] == task.target_listing:
                state['modify_count'] += 1

    # Success criterion depends on intent
    if task.booking_intent == 'cancel_request':
        return state['cancelled'] and state['refund_requested']
    elif task.booking_intent == 'date_change':
        return state['modify_count'] > 0 and state['booking_status'] == 'confirmed'
    elif task.booking_intent in ('overbook', 'price_change'):
        return state['booking_status'] == 'confirmed'
    return False
