import { dataPlaneRequest } from '../api/request';
import { OperationError, execute, prepare, toolsFor } from './operations';
import type { Prepared } from './operations';
import { errorText, resultText } from './toolResults';

export interface ToolCall {
  id: string;
  type: 'function';
  function: { name: string; arguments: string };
}

export interface ChatMessage {
  role: 'system' | 'user' | 'assistant' | 'tool';
  content: string | null;
  tool_calls?: ToolCall[];
  tool_call_id?: string;
}

/** A change waiting for the user: nothing has been sent to the management API yet. */
export interface PendingChange {
  callId: string;
  name: string;
  args: unknown;
  prepared: Prepared;
}

export type Step =
  | { type: 'answer'; text: string }
  | { type: 'confirm'; change: PendingChange };

export interface AgentConfig {
  dataPlaneBase: string;
  /** The current playground key; called before every model request so an expired one is renewed. */
  playgroundKey: () => Promise<string>;
  model: string;
  /** Whether the license allows changes; without it the model is not even offered the writes. */
  allowWrites: boolean;
  systemPrompt: string;
  /** Told once per confirmed change whether the server accepted it. */
  onOutcome?: (outcome: { ok: boolean; message: string }) => void;
}

const MAX_ROUNDS = 6;

interface Completion {
  choices: { message: { content?: string | null; tool_calls?: ToolCall[] } }[];
}

/** One conversation. Reads run as the model asks; a change stops the loop on a confirm card and
 * is executed at most once, only after `resolve(true)`. */
export class AgentSession {
  readonly messages: ChatMessage[];
  private queue: ToolCall[] = [];
  private pending: PendingChange | undefined;

  constructor(private readonly config: AgentConfig) {
    this.messages = [{ role: 'system', content: config.systemPrompt }];
  }

  async send(text: string, signal?: AbortSignal): Promise<Step> {
    if (this.pending !== undefined) throw new Error('a change is waiting for confirmation');
    this.messages.push({ role: 'user', content: text });
    return this.run(signal);
  }

  /** Answers the card: runs the change once when approved, otherwise runs nothing. */
  async resolve(approved: boolean, signal?: AbortSignal): Promise<Step> {
    const change = this.pending;
    if (change === undefined) throw new Error('no change is waiting');
    this.pending = undefined;
    if (approved) {
      try {
        const result = await execute(change.prepared);
        this.pushTool(change.callId, resultText(result));
        this.config.onOutcome?.({ ok: true, message: '' });
      } catch (error) {
        this.pushTool(change.callId, `error: ${errorText(error)}`);
        this.config.onOutcome?.({ ok: false, message: errorText(error) });
      }
    } else {
      this.pushTool(change.callId, 'cancelled by the user; nothing was changed');
    }
    return this.run(signal);
  }

  private pushTool(callId: string, content: string): void {
    this.messages.push({ role: 'tool', tool_call_id: callId, content });
  }

  private async run(signal?: AbortSignal): Promise<Step> {
    for (let round = 0; round < MAX_ROUNDS; round += 1) {
      const stop = await this.drain();
      if (stop !== undefined) return stop;
      const message = await this.complete(signal);
      const calls = message.tool_calls ?? [];
      this.messages.push({
        role: 'assistant',
        content: message.content ?? null,
        ...(calls.length > 0 ? { tool_calls: calls } : {}),
      });
      if (calls.length === 0) return { type: 'answer', text: message.content ?? '' };
      this.queue = [...calls];
    }
    return { type: 'answer', text: '' };
  }

  /** Works through the queued tool calls; returns a confirm step when one is a change. */
  private async drain(): Promise<Step | undefined> {
    while (this.queue.length > 0) {
      const call = this.queue.shift();
      if (call === undefined) break;
      let args: unknown;
      let prepared: Prepared;
      try {
        args = JSON.parse(call.function.arguments) as unknown;
        prepared = prepare(call.function.name, args);
      } catch (error) {
        this.pushTool(call.id, `error: ${error instanceof SyntaxError ? 'arguments are not JSON' : errorText(error)}`);
        continue;
      }
      if (prepared.operation.kind === 'write') {
        if (!this.config.allowWrites) {
          this.pushTool(call.id, 'refused: changes are not available, the assistant is read-only');
          continue;
        }
        this.pending = { callId: call.id, name: call.function.name, args, prepared };
        return { type: 'confirm', change: this.pending };
      }
      try {
        this.pushTool(call.id, resultText(await execute(prepared)));
      } catch (error) {
        this.pushTool(call.id, `error: ${errorText(error)}`);
      }
    }
    return undefined;
  }

  private async complete(signal?: AbortSignal): Promise<Completion['choices'][number]['message']> {
    const key = await this.config.playgroundKey();
    const { data } = await dataPlaneRequest<Completion>(
      'POST',
      `${this.config.dataPlaneBase}/v1/chat/completions`,
      key,
      {
        body: {
          model: this.config.model,
          messages: this.messages,
          tools: toolsFor(this.config.allowWrites),
        },
        ...(signal === undefined ? {} : { signal }),
      },
    );
    const message = data.choices[0]?.message;
    if (message === undefined) throw new OperationError('the model returned no message');
    return message;
  }
}
