"""SQLAlchemy ORM schema for ServicePulse AI V2 (15 entities, V2_DATA_DICTIONARY.md)."""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
from typing import Optional

from sqlalchemy import (
    Boolean,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    create_engine,
    event,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

from v2.config import DEFAULT_V2_DB_PATH


class V2Base(DeclarativeBase):
    """Declarative base for all V2 tables."""


def _enable_fk(dbapi_conn, _rec) -> None:
    cur = dbapi_conn.cursor()
    cur.execute("PRAGMA foreign_keys=ON")
    cur.close()


def create_v2_engine(db_path: Path | str = DEFAULT_V2_DB_PATH):
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    eng = create_engine(
        f"sqlite:///{db_path.as_posix()}",
        connect_args={"check_same_thread": False},
        future=True,
    )
    event.listen(eng, "connect", _enable_fk)
    return eng


def init_v2_db(eng) -> None:
    V2Base.metadata.create_all(bind=eng)


def make_v2_session_factory(eng):
    return sessionmaker(bind=eng, autoflush=False, autocommit=False, future=True)


class Dealership(V2Base):
    __tablename__ = "dealerships"

    dealership_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(80), nullable=False)
    region: Mapped[str] = mapped_column(String(40), nullable=False)
    daily_bay_capacity: Mapped[int] = mapped_column(Integer, nullable=False)
    price_tier: Mapped[float] = mapped_column(Float, nullable=False)
    base_csi_profile: Mapped[float] = mapped_column(Float, nullable=False)


class ServiceAdvisor(V2Base):
    __tablename__ = "service_advisors"

    advisor_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    dealership_id: Mapped[int] = mapped_column(Integer, ForeignKey("dealerships.dealership_id"), nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(80), nullable=False)
    experience_years: Mapped[int] = mapped_column(Integer, nullable=False)


class Customer(V2Base):
    __tablename__ = "customers"

    customer_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    email: Mapped[str] = mapped_column(String(160), nullable=False)
    phone: Mapped[str] = mapped_column(String(32), nullable=False)
    home_dealership_id: Mapped[int] = mapped_column(Integer, ForeignKey("dealerships.dealership_id"), nullable=False, index=True)
    tenure_start_date: Mapped[date] = mapped_column(Date, nullable=False)
    recorded_ts: Mapped[datetime] = mapped_column(DateTime, nullable=False)


class Vehicle(V2Base):
    __tablename__ = "vehicles"

    vehicle_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    customer_id: Mapped[int] = mapped_column(Integer, ForeignKey("customers.customer_id"), nullable=False, index=True)
    make: Mapped[str] = mapped_column(String(48), nullable=False)
    model: Mapped[str] = mapped_column(String(48), nullable=False)
    year: Mapped[int] = mapped_column(Integer, nullable=False)
    vin: Mapped[str] = mapped_column(String(32), unique=True, nullable=False)
    warranty_end_date: Mapped[date] = mapped_column(Date, nullable=False)
    annual_km_est: Mapped[int] = mapped_column(Integer, nullable=False)
    created_ts: Mapped[datetime] = mapped_column(DateTime, nullable=False)


class ContactPreferenceEvent(V2Base):
    __tablename__ = "contact_preference_events"

    pref_event_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    customer_id: Mapped[int] = mapped_column(Integer, ForeignKey("customers.customer_id"), nullable=False, index=True)
    sms_consent: Mapped[bool] = mapped_column(Boolean, nullable=False)
    email_consent: Mapped[bool] = mapped_column(Boolean, nullable=False)
    call_consent: Mapped[bool] = mapped_column(Boolean, nullable=False)
    opted_out: Mapped[bool] = mapped_column(Boolean, nullable=False)
    preferred_channel: Mapped[str] = mapped_column(String(16), nullable=False)
    event_ts: Mapped[datetime] = mapped_column(DateTime, nullable=False, index=True)
    recorded_ts: Mapped[datetime] = mapped_column(DateTime, nullable=False, index=True)


class Appointment(V2Base):
    __tablename__ = "appointments"

    appt_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    customer_id: Mapped[int] = mapped_column(Integer, ForeignKey("customers.customer_id"), nullable=False, index=True)
    vehicle_id: Mapped[int] = mapped_column(Integer, ForeignKey("vehicles.vehicle_id"), nullable=False, index=True)
    dealership_id: Mapped[int] = mapped_column(Integer, ForeignKey("dealerships.dealership_id"), nullable=False, index=True)
    scheduled_ts: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    slot_type: Mapped[str] = mapped_column(String(24), nullable=False)
    rescheduled_count: Mapped[int] = mapped_column(Integer, nullable=False)
    status: Mapped[str] = mapped_column(String(24), nullable=False)
    event_ts: Mapped[datetime] = mapped_column(DateTime, nullable=False, index=True)
    recorded_ts: Mapped[datetime] = mapped_column(DateTime, nullable=False, index=True)


class CancellationNoShow(V2Base):
    __tablename__ = "cancellations_no_shows"

    event_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    appt_id: Mapped[int] = mapped_column(Integer, ForeignKey("appointments.appt_id"), nullable=False, index=True)
    event_type: Mapped[str] = mapped_column(String(16), nullable=False)
    reason_code: Mapped[str] = mapped_column(String(32), nullable=False)
    event_ts: Mapped[datetime] = mapped_column(DateTime, nullable=False, index=True)
    recorded_ts: Mapped[datetime] = mapped_column(DateTime, nullable=False, index=True)


class RepairOrder(V2Base):
    __tablename__ = "repair_orders"

    ro_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    appt_id: Mapped[Optional[int]] = mapped_column(Integer, ForeignKey("appointments.appt_id"), nullable=True, index=True)
    vehicle_id: Mapped[int] = mapped_column(Integer, ForeignKey("vehicles.vehicle_id"), nullable=False, index=True)
    dealership_id: Mapped[int] = mapped_column(Integer, ForeignKey("dealerships.dealership_id"), nullable=False, index=True)
    advisor_id: Mapped[int] = mapped_column(Integer, ForeignKey("service_advisors.advisor_id"), nullable=False, index=True)
    odometer: Mapped[int] = mapped_column(Integer, nullable=False)
    promised_hours: Mapped[float] = mapped_column(Float, nullable=False)
    actual_hours: Mapped[float] = mapped_column(Float, nullable=False)
    status: Mapped[str] = mapped_column(String(24), nullable=False, index=True)
    is_repeat_repair: Mapped[bool] = mapped_column(Boolean, nullable=False)
    event_ts: Mapped[datetime] = mapped_column(DateTime, nullable=False, index=True)
    ro_close_ts: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True, index=True)
    recorded_ts: Mapped[datetime] = mapped_column(DateTime, nullable=False, index=True)


class ServiceLine(V2Base):
    __tablename__ = "service_lines"

    line_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    ro_id: Mapped[int] = mapped_column(Integer, ForeignKey("repair_orders.ro_id"), nullable=False, index=True)
    category: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    description: Mapped[str] = mapped_column(String(160), nullable=False)
    quoted_price: Mapped[float] = mapped_column(Float, nullable=False)
    final_price: Mapped[float] = mapped_column(Float, nullable=False)
    status: Mapped[str] = mapped_column(String(24), nullable=False)


class PaymentInvoice(V2Base):
    __tablename__ = "payments_invoices"

    invoice_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    ro_id: Mapped[int] = mapped_column(Integer, ForeignKey("repair_orders.ro_id"), nullable=False, unique=True, index=True)
    subtotal: Mapped[float] = mapped_column(Float, nullable=False)
    discount_amount: Mapped[float] = mapped_column(Float, nullable=False)
    tax: Mapped[float] = mapped_column(Float, nullable=False)
    total_paid: Mapped[float] = mapped_column(Float, nullable=False)
    payment_method: Mapped[str] = mapped_column(String(24), nullable=False)
    event_ts: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    recorded_ts: Mapped[datetime] = mapped_column(DateTime, nullable=False)


class Reminder(V2Base):
    __tablename__ = "reminders"

    reminder_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    customer_id: Mapped[int] = mapped_column(Integer, ForeignKey("customers.customer_id"), nullable=False, index=True)
    vehicle_id: Mapped[int] = mapped_column(Integer, ForeignKey("vehicles.vehicle_id"), nullable=False, index=True)
    channel: Mapped[str] = mapped_column(String(16), nullable=False)
    campaign_action: Mapped[str] = mapped_column(String(32), nullable=False)
    event_ts: Mapped[datetime] = mapped_column(DateTime, nullable=False, index=True)
    recorded_ts: Mapped[datetime] = mapped_column(DateTime, nullable=False, index=True)


class ReminderResponse(V2Base):
    __tablename__ = "reminder_responses"

    response_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    reminder_id: Mapped[int] = mapped_column(Integer, ForeignKey("reminders.reminder_id"), nullable=False, index=True)
    response_type: Mapped[str] = mapped_column(String(24), nullable=False)
    event_ts: Mapped[datetime] = mapped_column(DateTime, nullable=False, index=True)
    recorded_ts: Mapped[datetime] = mapped_column(DateTime, nullable=False, index=True)


class FeedbackComplaint(V2Base):
    __tablename__ = "feedback_complaints"

    feedback_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    ro_id: Mapped[int] = mapped_column(Integer, ForeignKey("repair_orders.ro_id"), nullable=False, index=True)
    customer_id: Mapped[int] = mapped_column(Integer, ForeignKey("customers.customer_id"), nullable=False, index=True)
    csat_score: Mapped[float] = mapped_column(Float, nullable=False)
    complaint_flag: Mapped[bool] = mapped_column(Boolean, nullable=False)
    complaint_type: Mapped[Optional[str]] = mapped_column(String(40), nullable=True)
    event_ts: Mapped[datetime] = mapped_column(DateTime, nullable=False, index=True)
    recorded_ts: Mapped[datetime] = mapped_column(DateTime, nullable=False, index=True)


class TargetWindow(V2Base):
    __tablename__ = "target_windows"

    tw_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    customer_id: Mapped[int] = mapped_column(Integer, ForeignKey("customers.customer_id"), nullable=False, index=True)
    vehicle_id: Mapped[int] = mapped_column(Integer, ForeignKey("vehicles.vehicle_id"), nullable=False, index=True)
    dealership_id: Mapped[int] = mapped_column(Integer, ForeignKey("dealerships.dealership_id"), nullable=False, index=True)
    due_date: Mapped[date] = mapped_column(Date, nullable=False, index=True)
    observation_date: Mapped[date] = mapped_column(Date, nullable=False, index=True)
    assigned_action: Mapped[Optional[str]] = mapped_column(String(32), nullable=True, index=True)
    assignment_prob: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    action_exposure_ts: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    booked: Mapped[Optional[bool]] = mapped_column(Boolean, nullable=True)
    booking_ts: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    attended: Mapped[Optional[bool]] = mapped_column(Boolean, nullable=True)
    completion_ts: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    skip: Mapped[Optional[bool]] = mapped_column(Boolean, nullable=True, index=True)
    is_mature: Mapped[bool] = mapped_column(Boolean, nullable=False, index=True)
    split: Mapped[Optional[str]] = mapped_column(String(16), nullable=True, index=True)
