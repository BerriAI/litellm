export type DeveloperStatus = "connected" | "notSignedIn" | "seatNotConnected" | "failing";

export interface RolloutDeveloper {
  name: string;
  email: string;
  team: string;
  extension: string;
  status: DeveloperStatus;
  reason: string;
  lastRequest: string;
  action: string | null;
}

export interface TeamSpend {
  team: string;
  developers: number;
  requests: number;
  spend: number;
}

export const ROLLOUT = {
  organization: "Northwind Bank",
  gatewayUrl: "https://litellm.northwind.example",
  developersInScope: 480,
  copilotSeatModels: 2,
  updatedAt: "2:05 PM, December 19, 2026",
  period: "December 1 to 19, 2026",
  bypassedRequests: 0,
};

export const STATUS_COUNTS: Record<DeveloperStatus, number> = {
  connected: 412,
  notSignedIn: 41,
  seatNotConnected: 19,
  failing: 8,
};

export const DEVELOPERS: RolloutDeveloper[] = [
  {
    name: "Priya Raman",
    email: "priya.raman@northwind.example",
    team: "Payments Platform",
    extension: "2.0.0",
    status: "connected",
    reason: "",
    lastRequest: "Dec 19, 2:01 PM",
    action: null,
  },
  {
    name: "Marcus Lee",
    email: "marcus.lee@northwind.example",
    team: "Core Banking",
    extension: "2.0.0",
    status: "connected",
    reason: "",
    lastRequest: "Dec 19, 1:58 PM",
    action: null,
  },
  {
    name: "Sofia Alvarez",
    email: "sofia.alvarez@northwind.example",
    team: "Data Platform",
    extension: "2.0.0",
    status: "connected",
    reason: "",
    lastRequest: "Dec 19, 1:47 PM",
    action: null,
  },
  {
    name: "Arjun Mehta",
    email: "arjun.mehta@northwind.example",
    team: "Core Banking",
    extension: "2.0.0",
    status: "failing",
    reason: "GitHub account has no Copilot seat",
    lastRequest: "Dec 17, 4:41 PM",
    action: "Request seat",
  },
  {
    name: "Lena Fischer",
    email: "lena.fischer@northwind.example",
    team: "Risk Engineering",
    extension: "2.0.0",
    status: "failing",
    reason: "December budget reached ($150.00 of $150.00)",
    lastRequest: "Dec 19, 11:20 AM",
    action: "Open budget",
  },
  {
    name: "Tomás Rivera",
    email: "tomas.rivera@northwind.example",
    team: "Mobile",
    extension: "1.4.2",
    status: "failing",
    reason: "Extension too old for this gateway",
    lastRequest: "Dec 18, 9:03 AM",
    action: "Send update notice",
  },
  {
    name: "Hannah Kim",
    email: "hannah.kim@northwind.example",
    team: "Mobile",
    extension: "2.0.0",
    status: "seatNotConnected",
    reason: "GitHub device code expired before she authorized",
    lastRequest: "Dec 16, 10:12 AM",
    action: "Send reminder",
  },
  {
    name: "Owen Brooks",
    email: "owen.brooks@northwind.example",
    team: "Risk Engineering",
    extension: "2.0.0",
    status: "seatNotConnected",
    reason: "Declined on GitHub's device page",
    lastRequest: "Dec 15, 3:30 PM",
    action: "Send reminder",
  },
  {
    name: "Yuki Tanaka",
    email: "yuki.tanaka@northwind.example",
    team: "Data Platform",
    extension: "2.0.0",
    status: "notSignedIn",
    reason: "Installed, has not signed in with SSO",
    lastRequest: "Never",
    action: "Send reminder",
  },
  {
    name: "Grace Okoye",
    email: "grace.okoye@northwind.example",
    team: "Payments Platform",
    extension: "Not installed",
    status: "notSignedIn",
    reason: "Policy delivered, extension not installed",
    lastRequest: "Never",
    action: "Send reminder",
  },
];

export const TEAM_SPEND: TeamSpend[] = [
  { team: "Core Banking", developers: 121, requests: 52310, spend: 9870.4 },
  { team: "Risk Engineering", developers: 96, requests: 39925, spend: 7402.15 },
  { team: "Mobile", developers: 88, requests: 33140, spend: 6133.6 },
  { team: "Payments Platform", developers: 38, requests: 21480, spend: 4218.9 },
  { team: "Data Platform", developers: 69, requests: 19865, spend: 3835.2 },
];
