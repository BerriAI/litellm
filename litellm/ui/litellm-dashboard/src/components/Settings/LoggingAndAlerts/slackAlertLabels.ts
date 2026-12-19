import type { ParseKeys } from "i18next";

import type { AlertType } from "./LoggingCallbacks/schema";

export const alerts_to_UI_NAME = {
  llm_exceptions: "loggingAndAlerts.alertTypes.labels.llmExceptions",
  llm_too_slow: "loggingAndAlerts.alertTypes.labels.llmTooSlow",
  llm_requests_hanging: "loggingAndAlerts.alertTypes.labels.llmRequestsHanging",
  budget_alerts: "loggingAndAlerts.alertTypes.labels.budgetAlerts",
  user_spend_thresholds: "loggingAndAlerts.alertTypes.labels.userSpendThresholds",
  user_spend_anomalies: "loggingAndAlerts.alertTypes.labels.userSpendAnomalies",
  db_exceptions: "loggingAndAlerts.alertTypes.labels.dbExceptions",
  daily_reports: "loggingAndAlerts.alertTypes.labels.dailyReports",
  outage_alerts: "loggingAndAlerts.alertTypes.labels.outageAlerts",
  region_outage_alerts: "loggingAndAlerts.alertTypes.labels.regionOutageAlerts",
  model_deprecation_warnings: "loggingAndAlerts.alertTypes.labels.modelDeprecationWarnings",
  performance_alerts: "loggingAndAlerts.alertTypes.labels.performanceAlerts",
  service_alerts: "loggingAndAlerts.alertTypes.labels.serviceAlerts",
  spend_alerts: "loggingAndAlerts.alertTypes.labels.spendAlerts",
} satisfies Partial<Record<AlertType, ParseKeys>>;

const changeAlertLabels = {
  agent_change_proposed: "loggingAndAlerts.alertTypes.labels.agentChangeProposed",
  agent_change_decided: "loggingAndAlerts.alertTypes.labels.agentChangeDecided",
} satisfies Partial<Record<AlertType, ParseKeys>>;

export const slackAlertLabels = (changeRequests: boolean): Partial<Record<AlertType, ParseKeys>> =>
  changeRequests ? { ...alerts_to_UI_NAME, ...changeAlertLabels } : alerts_to_UI_NAME;
