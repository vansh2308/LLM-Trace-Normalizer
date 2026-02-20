
from datetime import datetime, timezone
from typing import Optional
import time

import pytz
from dateutil import parser as dateutil_parser


def get_current_timestamp_ms() -> int:
    """Get current time as Unix milliseconds."""
    return int(time.time() * 1000)


def unix_ms_to_datetime(timestamp_ms: int) -> datetime:
    """Convert Unix milliseconds to datetime (UTC)."""
    return datetime.fromtimestamp(timestamp_ms / 1000.0, tz=timezone.utc)


def datetime_to_unix_ms(dt: datetime) -> int:
    """Convert datetime to Unix milliseconds."""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)


def parse_timestamp(
    timestamp: Optional[str | int | float | datetime],
    default_tz: Optional[str] = None
) -> Optional[datetime]:
    """Parse timestamp from multiple formats.
    
    Args:
        timestamp: ISO string, Unix seconds, Unix ms, or datetime
        default_tz: Default timezone if not in input (default: UTC)
        
    Returns:
        datetime in UTC or None if not parseable
    """
    if timestamp is None:
        return None
    
    if isinstance(timestamp, datetime):
        # Ensure UTC
        if timestamp.tzinfo is None:
            timestamp = timestamp.replace(tzinfo=timezone.utc)
        return timestamp.astimezone(timezone.utc)
    
    if isinstance(timestamp, (int, float)):
        # Detect Unix seconds vs milliseconds
        if timestamp > 1e11:  # Likely milliseconds
            return unix_ms_to_datetime(int(timestamp))
        else:  # Likely seconds
            return datetime.fromtimestamp(timestamp, tz=timezone.utc)
    
    if isinstance(timestamp, str):
        try:
            dt = dateutil_parser.isoparse(timestamp)
            if dt.tzinfo is None and default_tz:
                tz_obj = pytz.timezone(default_tz)
                dt = tz_obj.localize(dt)
            elif dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc)
        except (ValueError, TypeError):
            return None
    
    return None


def calculate_duration_ms(
    start_ts: int,
    end_ts: int,
    allow_negative: bool = False
) -> float:
    """Calculate duration in milliseconds.
    
    Args:
        start_ts: Start timestamp (Unix ms)
        end_ts: End timestamp (Unix ms)
        allow_negative: If False, use absolute value
        
    Returns:
        Duration in milliseconds
    """
    duration = float(end_ts - start_ts)
    if not allow_negative and duration < 0:
        duration = abs(duration)
    return duration


def round_timestamp(
    timestamp: int,
    precision: str = "milliseconds"
) -> int:
    """Round timestamp to specified precision.
    
    Args:
        timestamp: Unix timestamp in milliseconds
        precision: "milliseconds", "microseconds", "seconds"
        
    Returns:
        Rounded timestamp
    """
    if precision == "milliseconds":
        return timestamp
    elif precision == "microseconds":
        return int((timestamp * 1000) / 1000)  # No change for ms
    elif precision == "seconds":
        return int(timestamp / 1000) * 1000
    else:
        raise ValueError(f"Unknown precision: {precision}")


def is_clock_skew(
    start_ts: int,
    end_ts: int,
    threshold_ms: float = 10.0
) -> bool:
    """Check if timestamps have significant clock skew.
    
    Args:
        start_ts: Start timestamp (Unix ms)
        end_ts: End timestamp (Unix ms)
        threshold_ms: Skew threshold in milliseconds
        
    Returns:
        True if |end - start| < 0 and |delta| > threshold
    """
    if end_ts >= start_ts:
        return False
    
    skew = float(start_ts - end_ts)
    return skew > threshold_ms
