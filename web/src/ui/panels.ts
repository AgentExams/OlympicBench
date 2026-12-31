// Modal panels of the page shell: the event picker (every event with its pictogram) and the
// line-up picker (models from replays/index.json, seeds, Reference lane, lane cap).
import { h } from '../broadcast/dom';
import { providerMark } from '../broadcast/marks';
import { formatValue, tierBadge } from '../broadcast/model';
import { pictogram } from '../broadcast/pictograms';
import { EVENTS } from '../core/events';
import { modelInfo, teamForProvider } from '../teams/registry';
import { providerOrg } from '../broadcast/gfx';
import type { RosterState } from './controller';
import { type EventCardInfo, eventCard } from './landing';
import { icon } from './icons';
import type { LibEntry } from './library';
import { type AttemptMode, Roster, attemptEntries, attemptsForSelection } from './roster';

export class Modal {
  readonly el: HTMLDivElement;
  readonly body = h('div', 'sh-modal-body');
  private readonly head = h('div', 'sh-modal-head');
  private readonly foot = h('div', 'sh-modal-foot');
  private readonly card: HTMLDivElement;
  /** the element that had focus when the dialog opened; it gets focus back on close */
  private opener: HTMLElement | null = null;
  onClose: (() => void) | null = null;

  constructor(cls: string) {
    const close = h('button', 'sh-btn sh-btn--icon sh-modal-x', icon('close'));
    close.type = 'button';
    close.title = 'Close (Esc)';
    close.addEventListener('click', () => this.close());
    const card = h('div', `sh-modal ${cls}`, h('div', 'sh-modal-top', this.head, close), this.body, this.foot);
    card.setAttribute('role', 'dialog');
    card.setAttribute('aria-modal', 'true');
    this.card = card;
    this.el = h('div', 'sh-backdrop', card);
    this.el.addEventListener('pointerdown', (e) => {
      if (e.target === this.el) this.close();
    });
    // Tab and Shift+Tab cycle inside the open dialog
    this.el.addEventListener('keydown', (e) => {
      if (e.key !== 'Tab' || !this.open) return;
      const items = [...card.querySelectorAll<HTMLElement>('button:not(:disabled), input:not([hidden]):not(:disabled), [tabindex]:not([tabindex="-1"])')].filter((x) => x.offsetParent !== null);
      if (!items.length) return;
      const first = items[0];
      const last = items[items.length - 1];
      const at = document.activeElement;
      if (e.shiftKey && (at === first || !card.contains(at))) {
        e.preventDefault();
        last.focus();
      } else if (!e.shiftKey && (at === last || !card.contains(at))) {
        e.preventDefault();
        first.focus();
      }
    });
  }

  get open(): boolean {
    return this.el.classList.contains('is-open');
  }

  show(head: Node[], foot: Node[] = []): void {
    if (!this.open) {
      const at = document.activeElement;
      this.opener = at instanceof HTMLElement && at !== document.body && !this.el.contains(at) ? at : null;
    }
    this.head.replaceChildren(...head);
    this.foot.replaceChildren(...foot);
    this.foot.hidden = foot.length === 0;
    this.el.classList.add('is-open');
    const first = this.el.querySelector<HTMLElement>('.sh-modal-body button:not(:disabled), .sh-modal-body input:not([hidden])') ?? this.card.querySelector<HTMLElement>('.sh-modal-x');
    first?.focus({ preventScroll: true });
  }

  close(): void {
    if (!this.open) return;
    this.el.classList.remove('is-open');
    this.onClose?.();
    const opener = this.opener;
    this.opener = null;
    if (opener?.isConnected && this.el.contains(document.activeElement)) opener.focus({ preventScroll: true });
    else if (this.el.contains(document.activeElement)) (document.activeElement as HTMLElement).blur();
  }
}

export function eventPicker(modal: Modal, events: EventCardInfo[], current: string, pick: (id: string) => void): void {
  const grid = h('div', 'sh-ev-grid');
  for (const ev of events) {
    grid.append(
      eventCard(ev, {
        current: ev.id === current,
        onPick: (id) => {
          modal.close();
          pick(id);
        },
      }),
    );
  }
  modal.body.replaceChildren(grid);
  modal.show([h('div', 'sh-modal-title', h('b', null, 'Events'), h('span', null, `${EVENTS.length} finals · recorded MuJoCo physics`))]);
}

/** Keyboard shortcuts sheet ("?"). */
export function shortcutsPanel(modal: Modal): void {
  const rows: [string[], string][] = [
    [['Space'], 'Play / pause'],
    [['←', '→'], 'Back / forward 1 s (Shift: 0.1 s)'],
    [['1', '2', '3', '4'], 'Speed 1× · 0.5× · 0.25× · 0.1×'],
    [['E'], 'Events'],
    [['L'], 'Line-up'],
    [['C'], 'Next camera'],
    [['H'], 'Hide / show the controls'],
    [['F'], 'Fullscreen'],
    [['M'], 'Sound on / off'],
    [['S'], 'Screenshot with graphics'],
    [['R'], 'Record a clip'],
    [['?'], 'This sheet'],
    [['Esc'], 'Close'],
  ];
  const list = h('dl', 'sh-keys');
  for (const [keys, what] of rows) list.append(h('dt', null, ...keys.map((k) => h('kbd', null, k))), h('dd', null, what));
  modal.body.replaceChildren(list);
  modal.show([h('div', 'sh-modal-title', h('b', null, 'Keyboard'), h('span', null, 'Shortcuts'))]);
}

function seedLabel(e: LibEntry): { text: string; bad: boolean } {
  if (!e.valid) return { text: 'DNF', bad: true };
  const v = formatValue(e.raw_score, e.unit);
  return { text: `${v.num} ${v.unit}`, bad: false };
}

export interface RosterPanelActions {
  apply(entries: LibEntry[]): void;
  importFiles(files: File[]): void;
  notify(msg: string, kind?: 'info' | 'error'): void;
}

/** Fills the modal with the line-up picker for `state`. */
export function rosterPanel(modal: Modal, state: RosterState, act: RosterPanelActions): void {
  const initial = state.current.length ? state.current : [];
  const roster = new Roster(state.event, state.maxLanes, initial);
  let mode: AttemptMode = initial.length > 0 && initial.every((e) => e.median) ? 'median' : 'best';
  const modeButtons = (['best', 'median'] as const).map((id) => {
    const button = h('button', 'sh-seg-btn', id === 'best' ? 'Best' : 'Median');
    button.type = 'button';
    button.setAttribute('aria-label', `${id === 'best' ? 'Best' : 'Median'} attempts`);
    button.addEventListener('click', () => switchMode(id));
    return { id, button };
  });
  const modeControl = h('div', 'sh-seg sh-attempt-mode', ...modeButtons.map((x) => x.button));
  const count = h('span', 'sh-lanes');
  const hint = h('span', 'sh-hint');
  const list = h('div', 'sh-roster');
  const switchMode = (next: AttemptMode) => {
    if (next === mode) return;
    const { attempts: selected, missing } = attemptsForSelection(roster.entries as LibEntry[], state.groups, next, state.reference);
    if (missing.length) {
      act.notify(`${next === 'best' ? 'Best' : 'Median'} unavailable for ${missing.join(', ')}`, 'error');
      return;
    }
    mode = next;
    if (roster.size) {
      roster.clear();
      for (const entry of selected) roster.add(entry);
    }
    render();
  };
  const render = () => {
    // the list is rebuilt on every change: keyboard focus moves to the rebuilt control
    const focusKey = list.contains(document.activeElement) ? (document.activeElement as HTMLElement).dataset.key : undefined;
    count.textContent = `${roster.size} / ${state.maxLanes} lanes`;
    hint.textContent = roster.full ? `All ${state.maxLanes} lanes filled` : '';
    for (const { id, button } of modeButtons) {
      button.classList.toggle('is-on', mode === id);
      button.setAttribute('aria-pressed', String(mode === id));
    }
    list.replaceChildren();
    const rowFor = (label: string, sub: string, provider: string, agentId: string, source: string, seeds: LibEntry[], featured: LibEntry, median: LibEntry | null = null, ref = false) => {
      const inSeeds = seeds.filter((s) => roster.has(s));
      const on = inSeeds.length > 0;
      const selectedAttempt = mode === 'best' ? featured : median;
      const team = source === 'agent_submission' ? teamForProvider(provider) : teamForProvider('baseline');
      const toggle = h('button', `sh-switch${on ? ' is-on' : ''}`, h('span', 'sh-switch-knob'));
      toggle.type = 'button';
      toggle.setAttribute('role', 'switch');
      toggle.setAttribute('aria-checked', String(on));
      toggle.setAttribute('aria-label', `${label} · ${sub}`);
      toggle.title = on ? 'Remove from the line-up' : (selectedAttempt ? 'Add to the line-up' : `${mode === 'best' ? 'Best' : 'Median'} unavailable`);
      toggle.dataset.key = `switch:${agentId}:${featured.path}`;
      toggle.disabled = !on && (roster.full || !selectedAttempt);
      toggle.addEventListener('click', () => {
        if (on) inSeeds.forEach((s) => roster.remove(s));
        else if (selectedAttempt) roster.add(selectedAttempt);
        render();
      });
      const chips = h('div', 'sh-seeds');
      for (const s of seeds) {
        const l = seedLabel(s);
        const chip = h(
          'button',
          `sh-seed${roster.has(s) ? ' is-on' : ''}${l.bad ? ' is-bad' : ''}${s === featured ? ' is-featured' : ''}${s.median ? ' is-median' : ''}`,
          h('b', null, `Trial seed ${s.seed}`),
          h('span', null, l.text),
        );
        chip.type = 'button';
        chip.setAttribute('aria-pressed', String(roster.has(s)));
        chip.dataset.key = `seed:${s.path}`;
        chip.title = `${s.display_name} · seed ${s.seed} · ${s.normalized_score ?? 0} event points · ${s.valid ? 'valid' : 'invalid'} · ${tierBadge(s).text}${s === featured ? ' · featured (best valid seed)' : ''}${s.median ? ' · median (third by event points)' : ''}`;
        chip.disabled = !roster.has(s) && roster.full;
        chip.addEventListener('click', () => {
          const r = roster.toggle(s);
          if (!r.ok && r.reason === 'full') act.notify(`All ${state.maxLanes} lanes are filled`, 'error');
          render();
        });
        chips.append(chip);
      }
      const row = h(
        'div',
        `sh-roster-row${on ? ' is-on' : ''}${ref ? ' is-ref' : ''}`,
        toggle,
        providerMark({ team, provider, agentId, cls: 'ob-mark--ui' }),
        h('div', 'sh-roster-name', h('b', null, label), h('small', null, `${sub}${mode === 'median' && !median ? ' · median unavailable' : ''}`)),
        chips,
      );
      list.append(row);
    };
    for (const g of state.groups) {
      const submitted = g.source === 'agent_submission';
      const provider = submitted ? modelInfo(g.agent_id, { provider: g.provider }).provider : 'baseline';
      const team = provider === 'baseline'
        ? (submitted ? 'Provider unspecified' : 'Baseline policy')
        : providerOrg(provider, teamForProvider(provider).name);
      rowFor(g.display_name, `${team}${g.preview ? ' · preview data' : ''}`, provider, g.agent_id, g.source, g.seeds, g.featured, g.median);
    }
    const ref = state.reference;
    if (ref && !state.groups.some((g) => g.seeds.some((s) => s.url === ref.url))) {
      list.append(h('div', 'sh-roster-sep', 'Reference lane'));
      rowFor('Reference', 'Neutral livery · baseline policy · preview data', ref.provider, ref.agent_id, ref.source, [ref], ref, ref.median ? ref : null, true);
    }
    if (!state.groups.length && !ref) list.append(h('div', 'sh-empty-note', 'No replays recorded for this event yet. Import .olyr files below.'));
    if (state.imported) list.append(h('div', 'sh-roster-note', `${state.imported} imported replay${state.imported === 1 ? ' is' : 's are'} on stage; applying a line-up replaces ${state.imported === 1 ? 'it' : 'them'}.`));
    if (focusKey) {
      const again = [...list.querySelectorAll<HTMLElement>('[data-key]')].find((x) => x.dataset.key === focusKey);
      (again && !(again as HTMLButtonElement).disabled ? again : list.querySelector<HTMLElement>('button:not(:disabled)'))?.focus({ preventScroll: true });
    }
  };
  render();

  const file = h('input');
  file.type = 'file';
  file.accept = '.olyr,application/octet-stream';
  file.multiple = true;
  file.hidden = true;
  file.addEventListener('change', () => {
    if (file.files?.length) {
      modal.close();
      act.importFiles(Array.from(file.files));
    }
    file.value = '';
  });
  const importBtn = h('button', 'sh-btn sh-btn--ghost', icon('upload'), h('span', null, 'Import .olyr'));
  importBtn.type = 'button';
  importBtn.addEventListener('click', () => file.click());
  const reset = h('button', 'sh-btn sh-btn--ghost', h('span', null, 'Watch all'));
  reset.type = 'button';
  reset.title = 'Use each model’s selected attempt mode';
  reset.addEventListener('click', () => {
    const pool = state.groups.some((g) => !g.preview) ? state.groups.filter((g) => !g.preview) : state.groups;
    const attempts = attemptEntries(pool, mode);
    const missing = pool.filter((_, i) => attempts[i] === null).map((g) => g.display_name);
    if (missing.length) {
      act.notify(`${mode === 'best' ? 'Best' : 'Median'} unavailable for ${missing.join(', ')}`, 'error');
    }
    if (!attempts.some(Boolean)) return;
    roster.clear();
    for (const e of attempts) if (e) roster.add(e);
    render();
  });
  const apply = h('button', 'sh-btn sh-btn--primary', icon('check'), h('span', null, 'Start race'));
  apply.type = 'button';
  apply.addEventListener('click', () => {
    if (!roster.size) {
      act.notify('Pick at least one entrant', 'error');
      return;
    }
    modal.close();
    act.apply([...roster.entries] as LibEntry[]);
  });
  modal.body.replaceChildren(modeControl, list, file);
  modal.show(
    [h('span', 'sh-modal-picto', pictogram(state.event)), h('div', 'sh-modal-title', h('b', null, 'Line-up'), h('span', null, state.eventName)), count],
    [hint, h('span', 'sh-grow'), importBtn, reset, apply],
  );
}
