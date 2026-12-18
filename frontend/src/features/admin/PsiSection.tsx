import { AlertTriangle } from 'lucide-react';
import { Bar, BarChart, CartesianGrid, Legend, Tooltip, XAxis, YAxis } from 'recharts';
import type { DriftDashboard, DriftEntity, DriftIndicator } from '../../api/types';
import { Badge } from '../../components/ui/Badge';
import { Card } from '../../components/ui/Card';
import { StatusBadge } from '../../components/ui/StatusBadge';
import { Table, Td, Th } from '../../components/ui/Table';
import { cn } from '../../lib/cn';
import { formatDecimal, formatRatio } from '../../lib/format';
import { ChartCard, axisTick, ChartLegend, tooltipStyle } from './ChartCard';

export const ENTITY_LABEL: Record<DriftEntity, string> = { vacancies: 'Вакансии', resumes: 'Резюме' };
const ENTITY_SHARE: Record<DriftEntity, string> = { vacancies: 'Доля вакансий', resumes: 'Доля резюме' };

/**
 * Таблица PSI и диаграммы «эталон против текущего периода» для вакансий и резюме.
 * Строка выделяется, только если PSI строго больше порога.
 * @param data данные дашборда дрейфа
 */
export function PsiSection({ data }: { data: DriftDashboard }) {
  return (
    <>
      <Card title="Индекс стабильности популяции (PSI)">
        <Table caption="PSI по показателям">
          <thead>
            <tr>
              <Th>Показатель</Th>
              <Th>Данные</Th>
              <Th numeric>PSI</Th>
              <Th>Состояние</Th>
            </tr>
          </thead>
          <tbody>
            {data.indicators.map((i) => {
              const warn = i.psi !== null && i.psi > data.psi_threshold;
              return (
                <tr key={i.key} data-drift={warn ? 'warning' : 'ok'} className={cn(warn && 'bg-warning-soft')}>
                  <Td>{i.name}</Td>
                  <Td>{ENTITY_LABEL[i.entity]}</Td>
                  <Td numeric>{i.psi === null ? '—' : formatDecimal(i.psi)}</Td>
                  <Td>
                    {i.psi === null ? <span>{i.reason ?? 'Недостаточно данных'}</span> : <StatusBadge kind={warn ? 'drift' : 'ok'} />}
                  </Td>
                </tr>
              );
            })}
          </tbody>
        </Table>
        <p className="mt-3 text-sm text-text-muted">
          Порог предупреждения: PSI &gt; {formatRatio(data.psi_threshold)}. Для эмбеддингов PSI считается по
          распределению косинусного расстояния до центроида эталонного периода.
        </p>
      </Card>

      <div className="grid grid-cols-2 gap-6">
        {data.indicators.map((i) => (
          <IndicatorChart key={i.key} indicator={i} threshold={data.psi_threshold} />
        ))}
      </div>
    </>
  );
}

function truncateBin(value: unknown, maxLength = 18): string {
  const text = String(value);
  return text.length > maxLength ? `${text.slice(0, maxLength - 1)}…` : text;
}

/** Столбчатая диаграмма одного показателя с бейджем PSI и таблицей данных. */
function IndicatorChart({ indicator: i, threshold }: { indicator: DriftIndicator; threshold: number }) {
  if (i.psi === null) return <Card title={i.name}><p>{i.reason ?? 'Недостаточно данных'}</p><p>Эталон: {i.reference_size ?? 0}; текущая выборка: {i.current_size ?? 0}</p></Card>;
  const warn = i.psi > threshold;
  const rows = i.reference.map((r, idx) => ({ bin: r.bin, reference: r.share, current: i.current[idx]?.share ?? 0 }));
  const horizontal = rows.length > 12;
  const rotateLabels = !horizontal && rows.some((r) => r.bin.length > 8);
  const chartHeight = horizontal ? Math.max(280, rows.length * 24) : rotateLabels ? 280 : 200;
  return (
    <ChartCard
      title={i.name}
      unit={`${ENTITY_SHARE[i.entity]} · ${i.bins_label.toLowerCase()}`}
      height={chartHeight}
      className={horizontal ? 'col-span-2' : undefined}
      headerAction={
        <Badge tone={warn ? 'warning' : 'neutral'} className="shrink-0 tabular">
          {warn ? <AlertTriangle aria-hidden="true" size={14} strokeWidth={2} /> : null}
          PSI {i.psi === null ? '—' : formatDecimal(i.psi)}
        </Badge>
      }
      table={
        <Table caption={`${i.name}: эталон и текущий период`}>
          <thead>
            <tr>
              <Th>{i.bins_label}</Th>
              <Th numeric>Эталон</Th>
              <Th numeric>Текущий период</Th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.bin}>
                <Td>{r.bin}</Td>
                <Td numeric>{formatDecimal(r.reference)}</Td>
                <Td numeric>{formatDecimal(r.current)}</Td>
              </tr>
            ))}
          </tbody>
        </Table>
      }
    >
      {horizontal ? (
        <BarChart data={rows} layout="vertical" barGap={2} margin={{ top: 8, right: 16, bottom: 0, left: 0 }}>
          <CartesianGrid horizontal={false} stroke="var(--color-chart-grid)" />
          <XAxis type="number" tick={axisTick} tickLine={false} axisLine={false} tickFormatter={(v) => formatDecimal(Number(v))} />
          <YAxis
            type="category"
            dataKey="bin"
            width={220}
            tick={{ ...axisTick, fontSize: 11 }}
            tickLine={false}
            interval={0}
            tickFormatter={(v) => truncateBin(v, 30)}
          />
          <Tooltip contentStyle={tooltipStyle} formatter={(v) => formatDecimal(Number(v))} />
          <Legend verticalAlign="top" align="right" content={(props) => <ChartLegend payload={props.payload} />} />
          <Bar dataKey="reference" name="Эталон" fill="var(--color-chart-reference)" radius={[0, 4, 4, 0]} isAnimationActive={false} />
          <Bar dataKey="current" name="Текущий период" fill="var(--color-chart-1)" radius={[0, 4, 4, 0]} isAnimationActive={false} />
        </BarChart>
      ) : (
        <BarChart data={rows} barGap={2} margin={rotateLabels ? { top: 8, right: 12, bottom: 8, left: 0 } : undefined}>
          <CartesianGrid vertical={false} stroke="var(--color-chart-grid)" />
          <XAxis
            dataKey="bin"
            tick={rotateLabels ? { ...axisTick, fontSize: 11, textAnchor: 'end' } : axisTick}
            tickLine={false}
            interval={0}
            angle={rotateLabels ? -35 : 0}
            height={rotateLabels ? 76 : 30}
            tickFormatter={rotateLabels ? (v) => truncateBin(v) : undefined}
          />
          <YAxis tick={axisTick} tickLine={false} axisLine={false} tickFormatter={(v) => formatDecimal(Number(v))} />
          <Tooltip contentStyle={tooltipStyle} formatter={(v) => formatDecimal(Number(v))} />
          <Legend verticalAlign="top" align="right" content={(props) => <ChartLegend payload={props.payload} />} />
          <Bar dataKey="reference" name="Эталон" fill="var(--color-chart-reference)" radius={[4, 4, 0, 0]} isAnimationActive={false} />
          <Bar dataKey="current" name="Текущий период" fill="var(--color-chart-1)" radius={[4, 4, 0, 0]} isAnimationActive={false} />
        </BarChart>
      )}
    </ChartCard>
  );
}
