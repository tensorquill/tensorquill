import type { CheckParts, Incident, IncidentClass } from "./evidence";

export type DetectorState = "checked" | "warming" | "not_configured" | "unavailable" | "unknown" | "pending"
  | "partial" | "stale" | "incompatible" | "historical";

type MemberSource = "current" | "historical" | "pending";

export interface DetectorRow {
  kind: string;
  name: string;
  cls: IncidentClass;
  registered: boolean;
  state: DetectorState;
  reasons: string[];
  eligible: number[];
  expected: number[];
  through: number | null;
  affected: number[];
  groups: number;
  groupsTotal: number | null;
  occurrences: number | null;
  findings: Incident[];
  members: { item: Incident; basis: MemberSource; source: MemberSource; age: string; note: string }[];
  local: string[];
  localGroups: number;
  localOccurrences: number | null;
  localAffected: number[];
  historical: boolean;
}

export interface DetectorRegister {
  rows: DetectorRow[];
  total: number;
  checked: number | null;
  pending: boolean;
  fired: number;
  groups: number;
  groupsTotal: number | null;
  occurrences: number | null;
  ranks: number[];
  parts: CheckParts;
}

export type DetectorFilter = { query?: string; cls?: string; state?: string; rank?: number };
