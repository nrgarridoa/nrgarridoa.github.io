// Editor de SQL para Retos (CodeMirror 6). Mismo aspecto que el editor de Python del aula.
// Se compila con: npx esbuild entry.js --bundle --format=esm --minify --outfile=sqleditor.mjs
import { EditorView, keymap, highlightSpecialChars, drawSelection } from '@codemirror/view';
import { EditorState, Prec } from '@codemirror/state';
import { defaultKeymap, history, historyKeymap, indentWithTab } from '@codemirror/commands';
import { sql, SQLite } from '@codemirror/lang-sql';
import { syntaxHighlighting, HighlightStyle, indentOnInput, bracketMatching } from '@codemirror/language';
import { closeBrackets, closeBracketsKeymap } from '@codemirror/autocomplete';
import { tags as t } from '@lezer/highlight';

const idle = HighlightStyle.define([
  { tag: [t.keyword, t.operatorKeyword, t.definitionKeyword, t.modifier], color: '#FF7700', fontWeight: '600' },
  { tag: [t.string, t.special(t.string)], color: '#00AA00' },
  { tag: [t.comment, t.lineComment, t.blockComment], color: '#DD0000', fontStyle: 'italic' },
  { tag: [t.number, t.integer, t.float, t.bool, t.null], color: '#0F172A' },
  { tag: [t.standard(t.name), t.typeName, t.function(t.variableName)], color: '#900090' },
  { tag: [t.name, t.propertyName], color: '#0000FF' },
]);

const theme = EditorView.theme({
  '&': { backgroundColor: '#FFFFFF', color: '#0F172A', fontSize: '13.5px' },
  '.cm-content': { fontFamily: '"JetBrains Mono", ui-monospace, Menlo, Consolas, monospace', padding: '10px 4px', caretColor: '#059669' },
  '.cm-line': { padding: '0 10px' },
  '&.cm-focused': { outline: 'none' },
  '.cm-cursor': { borderLeftColor: '#059669' },
  '.cm-selectionBackground, &.cm-focused .cm-selectionBackground': { backgroundColor: 'rgba(16,185,129,.22)' },
  '.cm-matchingBracket': { backgroundColor: 'rgba(16,185,129,.25)', outline: 'none' },
  '.cm-scroller': { overflow: 'auto', lineHeight: '1.55' },
});

export function createEditor(parent, doc, { onRun, onChange }) {
  const run = () => { onRun && onRun('stay'); return true; };
  const state = EditorState.create({
    doc,
    extensions: [
      history(), drawSelection(), highlightSpecialChars(), indentOnInput(), bracketMatching(), closeBrackets(),
      sql({ dialect: SQLite }), syntaxHighlighting(idle), theme,
      Prec.highest(keymap.of([{ key: 'Shift-Enter', run }, { key: 'Mod-Enter', run }])),
      keymap.of([...closeBracketsKeymap, ...defaultKeymap, ...historyKeymap, indentWithTab]),
      EditorView.updateListener.of((u) => { if (u.docChanged && onChange) onChange(u.state.doc.toString()); }),
    ],
  });
  const view = new EditorView({ state, parent });
  return {
    view,
    getValue: () => view.state.doc.toString(),
    setValue: (v) => view.dispatch({ changes: { from: 0, to: view.state.doc.length, insert: v } }),
    focus: () => view.focus(),
  };
}
