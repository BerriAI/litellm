import type { Period } from "../insightsTypes";
import { groupBy } from "../groupBy";
import { addDays, daysIn } from "../periods";
import {
  ASTRA,
  DECEMBER_DAY_SHAPE,
  DEMO_BLOCKS,
  DEMO_COVERAGE,
  DEMO_ENGINEERING,
  DEMO_MODELS,
  DEMO_PEOPLE,
  type DemoBlock,
  type DemoPerson,
  CACHE_LIFT_BY_CLIENT,
  DEVELOPER,
  DEVELOPER_DAILY_ASTRA,
  DEVELOPER_DAILY_SESSIONS,
  MODELS_BY_CLIENT,
  SOL,
  type UsageTotals,
} from "./demoCatalog";

export interface DemoSession {
  day: string;
  user: string;
  team: string;
  project: string;
  client: string;
  model: string;
  task: string;
  cents: number;
  tokens: number;
  inputTokens: number;
  cachedTokens: number;
  improvable: boolean;
}

export interface DemoPullRequest {
  day: string;
  user: string;
  project: string;
  client: string | null;
  cycleHours: number;
}

export interface DemoDefect {
  day: string;
  project: string;
}

export interface DemoDeployment extends DemoDefect {
  leadHours: number;
  recoveryMinutes: number | null;
}

const INPUT_SHARE = 0.93;
const UNLINKED_PR_SHARE = 0.08;
const LINK_WINDOW_DAYS = 14;
const ENGINEERING_PROJECTS = ["web-app", "public-api", "mobile-app", "infrastructure"];

const sum = (values: readonly number[]): number => values.reduce((total, value) => total + value, 0);

const noise = (seed: number): number => {
  const a = Math.imul(seed ^ (seed >>> 15), 0x2c1b3c6d);
  const b = Math.imul(a ^ (a >>> 12), 0x297a2d39);
  return ((b ^ (b >>> 15)) >>> 0) / 4_294_967_296;
};

const pick = <T>(items: readonly T[], seed: number): T => items[Math.floor(noise(seed) * items.length)];

export const apportion = (total: number, weights: readonly number[]): number[] => {
  const weightSum = sum(weights);
  const exact = weights.map((weight) => (weight / weightSum) * total);
  const missing = Math.round(total - sum(exact.map(Math.floor)));
  const byRemainder = exact.map((_, i) => i).sort((a, b) => (exact[b] % 1) - (exact[a] % 1) || a - b);
  const topped = new Set(byRemainder.slice(0, missing));
  return exact.map((value, i) => Math.floor(value) + (topped.has(i) ? 1 : 0));
};

const isLatest = (block: DemoBlock): boolean => block.end === DEMO_COVERAGE.end;

const isWeekend = (day: string): boolean => [0, 6].includes(new Date(`${day}T00:00:00Z`).getUTCDay());

const dayWeights = (block: Period & DemoBlock, seed: number): number[] =>
  daysIn(block).map((day, i) => {
    const shape = isLatest(block) ? DECEMBER_DAY_SHAPE[i] : Number(isWeekend(day)) * -0.9 + 1;
    return shape * (0.6 + noise(seed * 101 + i));
  });

interface Draft {
  day: string;
  person: DemoPerson;
  task: string;
  seed: number;
}

const draftSessions = (block: DemoBlock, person: DemoPerson, personSeed: number, scale: number): Draft[] => {
  const tasks = Object.keys(person.taskCents);
  const counts = apportion(
    Math.max(tasks.length, Math.round(person.sessions * scale)),
    Object.values(person.taskCents),
  );
  const fixed = isLatest(block) && person.id === DEVELOPER;
  const days = daysIn(block);
  return tasks.flatMap((task, taskIndex) => {
    const seed = personSeed * 37 + taskIndex;
    const daily = fixed ? DEVELOPER_DAILY_SESSIONS[task] : apportion(counts[taskIndex], dayWeights(block, seed));
    return days.flatMap((day, dayIndex) =>
      Array.from({ length: daily[dayIndex] }, (_, n) => ({ day, person, task, seed: seed * 9973 + dayIndex * 61 + n })),
    );
  });
};

const developerModels = (drafts: readonly Draft[]): ReadonlyMap<Draft, string> => {
  const byDay = groupBy(
    drafts.filter(({ person }) => person.id === DEVELOPER),
    ({ day }) => day,
  );
  return new Map(
    [...byDay].flatMap(([day, sessions]) => {
      const astra = DEVELOPER_DAILY_ASTRA[Number(day.slice(8)) - 1];
      return sessions.map((draft, i) => {
        const takesAstra = Math.floor(((i + 1) * astra) / sessions.length) > Math.floor((i * astra) / sessions.length);
        return [draft, takesAstra ? ASTRA : SOL] as const;
      });
    }),
  );
};

const costPerToken = new Map(DEMO_MODELS.map((model) => [model.value, model.costPerToken]));

const groupSessions = (block: DemoBlock, people: readonly DemoPerson[], totals: UsageTotals): DemoSession[] => {
  const latestCents = sum(people.flatMap(({ taskCents }) => Object.values(taskCents)));
  const scale = isLatest(block) ? 1 : totals.cents / latestCents;
  const blockSeed = Number(block.start.replaceAll("-", ""));
  const drafts = people.flatMap((person, i) => draftSessions(block, person, blockSeed + i * 17, scale));
  const fixedModels = isLatest(block) ? developerModels(drafts) : new Map<Draft, string>();
  const tagged = drafts.map((draft) => {
    const client = pick(draft.person.clients, draft.seed + 1);
    const model = fixedModels.get(draft) ?? pick(MODELS_BY_CLIENT[client], draft.seed + 2);
    const weight = (costPerToken.get(model) ?? 1) * (0.6 + 0.8 * noise(draft.seed + 3));
    return { ...draft, client, model, weight, project: pick(draft.person.projects, draft.seed + 4) };
  });

  const groups = [...groupBy(tagged, ({ person, task }) => `${person.id}/${task}`).values()];
  const groupCents = apportion(
    totals.cents,
    groups.map(([{ person, task }]) => person.taskCents[task]),
  );
  const priced = groups.flatMap((group, i) => {
    const cents = apportion(
      groupCents[i],
      group.map(({ weight }) => weight),
    );
    return group.map((session, j) => ({ ...session, cents: cents[j] }));
  });
  const tokens = apportion(
    totals.tokens,
    priced.map(({ cents, model, seed }) => (cents / (costPerToken.get(model) ?? 1)) * (0.8 + 0.4 * noise(seed + 5))),
  );

  const inputTokens = tokens.map((count) => Math.round(count * INPUT_SHARE));
  const rawShare = priced.map(({ client, seed }) => CACHE_LIFT_BY_CLIENT[client] + 0.08 * (noise(seed + 6) - 0.5));
  const drift = sum(rawShare.map((share, i) => share * inputTokens[i])) / sum(inputTokens);
  const cachedShare = rawShare.map((share) => share - drift + totals.cachedShare);
  const byShare = cachedShare.map((_, i) => i).sort((a, b) => cachedShare[a] - cachedShare[b]);
  const improvable = new Set(byShare.slice(0, totals.improvable));

  return priced.map(({ day, person, project, client, model, task, cents }, i) => ({
    day,
    user: person.id,
    team: person.team,
    project,
    client,
    model,
    task,
    cents,
    tokens: tokens[i],
    inputTokens: inputTokens[i],
    cachedTokens: Math.round(inputTokens[i] * cachedShare[i]),
    improvable: improvable.has(i),
  }));
};

const engineers = DEMO_PEOPLE.filter(({ team }) => team === DEMO_ENGINEERING);
const others = DEMO_PEOPLE.filter(({ team }) => team !== DEMO_ENGINEERING);

const spreadAround = (middle: number, index: number, step: number, width: number): number => {
  const offset = Math.floor(index / 2) % width;
  return middle + (index % 2 === 0 ? offset : -offset) * step;
};

const eventDays = (block: DemoBlock, count: number, seed: number): string[] => {
  const perDay = apportion(count, dayWeights(block, seed));
  return daysIn(block).flatMap((day, i) => Array.from({ length: perDay[i] }, () => day));
};

const linkedClient = (
  sessions: readonly DemoSession[],
  { day, project }: { day: string; project: string },
  seed: number,
): string | null => {
  if (noise(seed) < UNLINKED_PR_SHARE) return null;
  const earliest = addDays(day, -LINK_WINDOW_DAYS);
  const recent = sessions.filter((session) => session.day <= day && session.day >= earliest);
  const sameProject = recent.filter((session) => session.project === project);
  const candidates = sameProject.length > 0 ? sameProject : recent;
  return candidates.length > 0 ? pick(candidates, seed + 1).client : null;
};

const pullRequests = (
  block: DemoBlock,
  sessionsByUser: ReadonlyMap<string, readonly DemoSession[]>,
): DemoPullRequest[] => {
  const seed = Number(block.start.replaceAll("-", "")) + 500;
  const perPerson = apportion(
    block.mergedPrs,
    engineers.map(({ mergedPrs }) => mergedPrs),
  );
  const authors = engineers.flatMap((person, i) => Array.from({ length: perPerson[i] }, () => person));
  const days = eventDays(block, block.mergedPrs, seed);
  const shuffled = authors.map((_, i) => i).sort((a, b) => noise(seed + a) - noise(seed + b));
  return authors.map((person, i) => {
    const opened = { day: days[shuffled[i]], project: pick(person.projects, seed + i * 7) };
    return {
      ...opened,
      user: person.id,
      client: linkedClient(sessionsByUser.get(person.id) ?? [], opened, seed + i * 11),
      cycleHours: spreadAround(block.cycleHours, shuffled[i], 1, 7),
    };
  });
};

const defects = (block: DemoBlock): DemoDefect[] =>
  eventDays(block, block.defects, Number(block.start.slice(5, 7)) + 900).map((day, i) => ({
    day,
    project: ENGINEERING_PROJECTS[i % ENGINEERING_PROJECTS.length],
  }));

const deployments = (block: DemoBlock): DemoDeployment[] => {
  const gap = Math.floor(block.deployments / block.failures);
  return eventDays(block, block.deployments, Number(block.start.slice(5, 7)) + 700).map((day, i) => {
    const failure = i % gap === gap - 1 ? Math.floor(i / gap) : block.failures;
    return {
      day,
      project: ENGINEERING_PROJECTS[i % ENGINEERING_PROJECTS.length],
      leadHours: spreadAround(block.leadHours, i, 1, 6),
      recoveryMinutes:
        failure < block.failures ? block.recoveryMinutes + (failure - (block.failures - 1) / 2) * 8 : null,
    };
  });
};

export interface DemoRecords {
  sessions: readonly DemoSession[];
  pullRequests: readonly DemoPullRequest[];
  defects: readonly DemoDefect[];
  deployments: readonly DemoDeployment[];
}

const buildRecords = (): DemoRecords => {
  const sessions = DEMO_BLOCKS.flatMap((block) => [
    ...groupSessions(block, engineers, block.engineering),
    ...groupSessions(block, others, block.others),
  ]);
  const sessionsByUser = groupBy(sessions, ({ user }) => user);
  return {
    sessions,
    pullRequests: DEMO_BLOCKS.flatMap((block) => pullRequests(block, sessionsByUser)),
    defects: DEMO_BLOCKS.flatMap(defects),
    deployments: DEMO_BLOCKS.flatMap(deployments),
  };
};

const cache = new Map<"records", DemoRecords>();

export const demoRecords = (): DemoRecords => {
  const records = cache.get("records") ?? buildRecords();
  cache.set("records", records);
  return records;
};
