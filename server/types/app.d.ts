import type { RunListing, RunStatus, RunSummary } from "./api";
import type { CheckParts, FirstThresholds, Incident, IncidentsPage, JoinedRank, Reading, Report } from "./evidence";
import type { CatalogQuery, RecordDescriptor } from "./measurements";
import type { Inspection, Peer, Selection, StepRange } from "./selection";

export type Area = keyof typeof import("../ui/js/logic/routes.js").AREAS;
export type AreaRoute = { view: Area; run: string; key?: never; rank?: number };
export type IncidentRoute = { view: "incident"; run: string; key: string; local?: true; legacy?: true };
export type RunRoute = AreaRoute | IncidentRoute;
export type Route = RunRoute
  | { view: "runs"; run?: never; key?: never }
  | { view: "missing"; path?: string; run?: never; key?: never }
  | { view: "unavailable"; run: string; key?: never };
export type ParsedRoute = Exclude<Route, { view: "unavailable" }> | { view: "local"; run: string; pointer: string };

export type FirstRow =
  | { rank: number; attempt: number; step: number; through?: number; storedAttempt?: number; failed?: never }
  | { rank: number; failed: unknown; attempt?: never; step?: never; through?: never; storedAttempt?: never };

export interface Segment {
  attempt: number;
  first: number;
  replaced: { first: number; last: number } | null;
}

export interface RankAttempts {
  rank: number;
  segments: Segment[];
}

interface StatusRead {
  status: RunStatus | null;
  notRead: string[];
  old: boolean;
  ranks: JoinedRank[];
}

export interface RunBase extends StatusRead {
  source: Pick<RunSummary, "state" | "status_written_ms">;
  capture: ReturnType<typeof import("../ui/js/logic/freshness").captureReading>;
  runId: string;
  statusMissing: boolean;
  summary: Omit<RunSummary, "state"> & { state: RunSummary["state"] | undefined };
  stepsChanged: boolean;
  listed: IncidentsPage;
  incidents: Incident[];
  starts: (FirstRow | null)[];
  last: number | null;
  progress: number | null;
  noSteps: boolean;
  storedRank: number | null;
  hasJudge: boolean;
  withReports: boolean;
  withAttempts: boolean;
  readAt: number;
}

export interface RunData extends RunBase {
  comparisonPending?: boolean;
  comparisonFailure?: { item: Incident; problem: ReadProblem };
  first: number | null;
  pending: boolean;
  judged: number | null;
  reports: Report[];
  earlierRetention?: { rank: number; at: number; retention: import("./capture").Retention }[];
  reading: Reading;
  attempts: RankAttempts[];
  attemptsReading: Omit<Reading, "earlier">;
  firstThresholds: FirstThresholds;
  readsOn?: boolean;
  token?: never;
}

export interface RanksData extends StatusRead {
  source?: Pick<RunSummary, "state" | "status_written_ms">;
  capture?: never;
  byClock: boolean;
  token: string | null;
  summary?: never;
  incidents?: never;
  reports?: never;
  reading?: never;
  pending?: never;
  readAt?: never;
}

export type WorkspaceData = RunData | RanksData;

export interface SavedFinding {
  key: string | null;
  address?: string | null;
  step: Incident["step"];
  rank: Incident["rank"];
  attempt: number | null;
  at: number;
  lost?: boolean;
}

export interface FocusMark {
  tag: string;
  href: string | null;
  id: string | null;
  start?: number | null;
  end?: number | null;
  fold?: string | null;
  cls: string | null;
}

export interface WorkspaceState {
  selection?: SavedFinding | null;
  evidenceOpen?: boolean;
  evidence?: import("../ui/js/views/investigation.js").Evidence | null;
  inspection?: Selection;
  peer?: Peer | null;
}

export interface Place {
  preview?: { open: boolean; json: boolean; scrollTop: number; scrollLeft: number };
  modelFinding?: import("../ui/js/views/model-detail.js").ModelPlace;
  recovery?: boolean;
  detectors?: import("./register").DetectorFilter;
  disputed?: { rank: number; key: string };
  removedByOwner?: { rank: number; key: string };
  y?: number;
  disclosed?: Set<string>;
  service?: Map<string, { page: number; scrollLeft: number; scrollTop: number }>;
  focus?: FocusMark | null;
  ranks?: number;
  selection?: SavedFinding | null;
  zoom?: { from: number; to: number } | null;
  points?: number;
  catalog?: CatalogState;
  grid?: GridState;
}

export interface Stale {
  lastGood: number | null;
  reportChanged?: boolean;
  drawFailed?: boolean;
  failing?: boolean;
  overdue?: boolean;
}

export interface ListState {
  query: string;
  more: number;
  details?: { clear(): void };
}

export interface Context {
  list: ListState;
  onLocal?(listener: (state: import("./local").LocalState) => void): void;
  place: Place;
  inspect?: Inspection;
  readonly signal: AbortSignal;
  readonly refreshing: boolean;
  readonly revalidating: boolean;
  random(): number;
  current(): boolean;
  workspace(data: WorkspaceData): ReturnType<typeof import("../ui/js/logic/top-bar.js").workspaceFacts> | undefined;
  redraw(draw: () => void): void;
  crumbs(items: { text: string; code?: boolean; href?: string; title?: string }[]): void;
  read(live: boolean, idle?: number | null, at?: number): void;
  reportChanged(): void;
  failedRead(error: unknown): void;
  failedDraw(error: unknown): void;
  onTeardown(release: () => void): void;
}

export type WorkspaceContext = Context & { inspect: Inspection };

export interface View<R extends Route = Route> {
  render(target: HTMLElement, route: R, ctx: Context, again: boolean): Promise<void>;
  stale?(target: HTMLElement, stale: Stale): void;
}

export interface ShellOptions {
  main: HTMLElement;
  crumbs: HTMLElement;
  forRoute(route: Route): View;
  visible?(): boolean;
  clock?(ms: number): string;
  random?(): number;
}

export interface CatalogState {
  query: CatalogQuery & { rank?: string };
  pages: string[];
  selected?: Pick<RecordDescriptor, "id" | "rank"> & {
    history: string | null;
    generation: string;
    description: string;
    at: number;
    pages: string[];
  };
  conflict?: string;
  tableTop?: number;
  listTop?: number;
  closed?: Set<string | null>;
}

export interface GridState {
  open: Set<string>;
  wide: Set<string>;
  choices: Map<string, string>;
  tables: Map<string, {
    id: string;
    attempt?: string;
    range?: StepRange | null;
    generation: string;
    tokens: string[];
    open: boolean;
    y: number;
  }>;
}

export type ReadProblem = import("../ui/js/logic/freshness.js").ReadProblem & {
  code?: string;
  message?: string;
};

export interface ListFailure {
  error: ReadProblem;
  at: number;
  tries: number;
  wait: number;
}

export interface ListDetail extends Pick<RunData, "status" | "notRead" | "stepsChanged" | "incidents" | "starts"> {
  summary: Omit<RunSummary, "manifest">;
  written: RunListing["status_written_ms"];
  last: RunListing["last_step"];
  counts: RunListing["incidents"];
  first: number;
  at: number;
  failed: ListFailure | null;
  parts?: CheckParts;
  pending?: boolean;
}

export type DetailRead = ListDetail | { failed: ListFailure; summary?: never; incidents?: never };
export interface ListEntry {
  run: RunListing;
  kept: ListDetail | null;
  noSteps: boolean;
  conflict: boolean;
  attention: boolean;
  limited?: boolean;
  failure?: ListFailure | null;
  old?: boolean | null;
}

export interface Listing {
  facts?: never;
  entries: ListEntry[];
  token: string | null;
  listedAt: number;
  changed?: boolean;
  withheld: number;
  readsOn: boolean | null;
}
