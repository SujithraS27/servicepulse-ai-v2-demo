export interface HealthResponse {
  status: string;
  api_version: string;
  database_connected: boolean;
  customers_count: number;
  mature_windows_scored: number;
  churn_models_loaded: string[];
  t_learner_loaded: boolean;
  simulated_data_only: boolean;
}

export interface RiskFactorItem {
  feature: string;
  label: string;
  value: number | null;
  importance: number;
  direction: "increases_risk" | "reduces_risk" | "neutral";
}

export interface ConsentStatus {
  sms_consent: boolean;
  email_consent: boolean;
  call_consent: boolean;
  preferred_channel: string;
  opted_out: boolean;
}

export interface RecommendationSummary {
  recommended_action: string;
  display_action: string;
  eligible: boolean;
  eligibility_reason: string;
  p_book_action: number;
  p_book_reminder: number;
  expected_attendance_rate: number;
  estimated_incremental_completions: number;
  expected_contribution: number;
  contact_cost: number;
  discount_cost: number;
  estimated_incremental_net_value: number;
  simulated_label: string;
}

export interface CustomerListItem {
  customer_id: number;
  name: string;
  dealership_id: number;
  dealership_name: string;
  vehicle_make: string | null;
  vehicle_model: string | null;
  vehicle_year: number | null;
  last_service_date: string | null;
  next_due_date: string | null;
  churn_probability: number;
  risk_category: "High" | "Medium" | "Low";
  segment: "Persuadables" | "Sure Things" | "Lost Causes" | "Sleeping Dogs";
  recommended_action: string;
  estimated_incremental_net_value: number;
  wallet_gap_count: number;
}

export interface CustomerListResponse {
  total: number;
  page: number;
  page_size: number;
  items: CustomerListItem[];
}

export interface ServiceHistoryItem {
  ro_id: number;
  event_ts: string;
  status: string;
  odometer: number | null;
  final_total: number | null;
  is_repeat_repair: boolean;
  advisor_name: string | null;
}

export interface DeclinedJobItem {
  ro_id: number;
  category: string;
  description: string;
  quoted_price: number;
}

export interface WalletCategoryItem {
  category: string;
  label: string;
  state: string;
  confidence_label: string;
  last_completed_ts: string | null;
  completed_count: number;
  declined_count: number;
}

export interface CustomerDetailResponse {
  customer_id: number;
  name: string;
  email: string | null;
  phone: string | null;
  dealership_id: number;
  dealership_name: string;
  dealership_region: string;
  tenure_start_date: string | null;
  vehicle: {
    vehicle_id: number;
    make: string | null;
    model: string | null;
    year: number | null;
    vin: string | null;
    warranty_end_date: string | null;
    warranty_active: boolean;
    odometer_imputed: number | null;
  };
  last_service_date: string | null;
  next_due_date: string | null;
  observation_date: string | null;
  churn_probability: number;
  churn_raw_probability: number;
  churn_calibrator: string;
  risk_category: string;
  segment: string;
  segment_note: string;
  segment_borderline?: boolean;
  segment_confidence?: string;
  segment_threshold_margin?: number;
  top_risk_factors: RiskFactorItem[];
  consent: ConsentStatus;
  recommendation: RecommendationSummary;
  action_comparisons?: {
    action: string;
    display_action: string;
    eligible: boolean;
    eligibility_reason: string;
    p_book_action: number;
    p_book_reminder: number;
    attend_rate: number;
    incremental_completions: number;
    discount_cost: number;
    contact_cost: number;
    expected_net_incremental_value: number;
  }[];
  service_history: ServiceHistoryItem[];
  declined_jobs: DeclinedJobItem[];
  wallet_gaps: WalletCategoryItem[];
}
