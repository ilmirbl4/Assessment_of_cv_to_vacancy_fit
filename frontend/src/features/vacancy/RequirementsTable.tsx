import { Link } from 'react-router';
import type { NerSources, Requirement } from '../../api/types';
import { Alert } from '../../components/ui/Alert';
import { Card } from '../../components/ui/Card';
import { StatusBadge } from '../../components/ui/StatusBadge';
import { Table, Td, Th } from '../../components/ui/Table';
import { cn } from '../../lib/cn';

const rowTint: Record<Requirement['status'], string | false> = {
  covered: false,
  partially_covered: 'bg-warning-soft/40',
  not_covered: 'bg-danger-soft/40',
  not_assessable: false,
};

/**
 * Таблица «Требования вакансии» (№, Требование, Цитата из резюме, Статус) и подсказка о непокрытых требованиях.
 * Цитата — фраза резюме, которой кросс-энкодер покрывает требование.
 * @param requirements требования с вердиктом и цитатой
 */
export function RequirementsTable({
  requirements,
  sources,
}: {
  requirements: Requirement[];
  sources?: NerSources | null;
}) {
  const hasGaps = requirements.some((r) => r.evaluated !== false && (r.status === 'not_covered' || r.status === 'partially_covered'));
  if (requirements.length === 0) {
    return (
      <Card title="Требования вакансии">
        <Alert variant="info">
          Модель не выделила требований в тексте вакансии. Обработка завершена успешно — это пустой результат NER,
          а не ошибка. Процент соответствия по такой вакансии не рассчитывается.
        </Alert>
      </Card>
    );
  }
  return (
    <Card title="Требования вакансии">
      <Table
        caption="Требования вакансии и их покрытие резюме"
        className="table-fixed [overflow-wrap:anywhere] max-md:block max-md:[&_tbody]:block max-md:[&_tr]:block max-md:[&_td]:block"
      >
        <thead className="max-md:sr-only">
          <tr>
            <Th className="w-14">№</Th>
            <Th>Требование</Th>
            <Th>Цитата из резюме</Th>
            <Th className="w-52">Статус</Th>
          </tr>
        </thead>
        <tbody>
          {requirements.map((r) => {
            const reviewBlocks = [...new Set(r.occurrences?.flatMap((occ) => occ.review ? [occ.review.text] : []))];
            const unevaluatedLabel = r.evaluation_error ? 'Ошибка оценки' : r.modality === 'NOT_REQUIRED'
              ? 'Необязательное'
              : r.modality === 'UNSPECIFIED' ? 'Условие требует уточнения' : 'Не оценивалось';
            return (
              <tr key={r.number} className={cn(r.evaluated !== false && rowTint[r.status])}>
                <Td className="tabular"><span className="md:hidden">Требование № </span>{r.number}</Td>
                <Td data-user-content>
                  {r.text}
                  {reviewBlocks.map((block) => (
                    <q key={block} className="mt-1 block whitespace-pre-wrap text-sm text-text-muted">{block}</q>
                  ))}
                  {sources && r.occurrences?.some((occ) => occ.offset_schema === 'raw-codepoints-v1') ? (
                    <details className="mt-1 text-sm text-text-muted">
                      <summary className="cursor-pointer">Вхождения в вакансии</summary>
                      <ul className="mt-1 space-y-1">
                        {r.occurrences.map((occ) => {
                          const index = occ.source_item_index;
                          const raw = occ.source_field === 'skills' && index !== null
                            ? sources.skills_raw[index]
                            : sources.requirements_raw;
                          const quote = Array.from(raw).slice(occ.span_start, occ.span_end).join('');
                          return (
                            <li key={JSON.stringify([occ.source_field, index, occ.span_start, occ.span_end])}>
                              {index === null ? 'Требования' : `Навыки, пункт ${index + 1}`}{' '}
                              <q className="whitespace-pre-wrap">{quote}</q>
                            </li>
                          );
                        })}
                      </ul>
                    </details>
                  ) : null}
                </Td>
                <Td>
                  {r.evaluated !== false && (r.status === 'covered' || r.status === 'partially_covered') && r.resume_quote ? (
                    <>
                      {r.status === 'partially_covered' ? (
                        <span className="block font-medium">Частично подтверждено</span>
                      ) : <span className="md:hidden">Цитата из резюме </span>}
                      <q data-user-content className="block whitespace-pre-wrap text-text-muted [overflow-wrap:anywhere]">
                        {r.resume_quote}
                      </q>
                    </>
                  ) : (
                    <span className="text-text-muted">
                      <span aria-hidden="true">—</span>
                      {r.evaluated !== false ? (
                        <span className="sr-only">{r.status === 'not_assessable' ? 'Требование не удалось оценить' : 'Подходящей фразы в резюме нет'}</span>
                      ) : null}
                    </span>
                  )}
                </Td>
                <Td>
                  {reviewBlocks.length > 0
                    ? 'Требует ручной проверки'
                    : r.evaluated === false ? unevaluatedLabel : <StatusBadge kind={r.status} />}
                  {r.modality === 'PREFERRED' ? <div className="text-sm text-text-muted">Желательное</div> : null}
                </Td>
              </tr>
            );
          })}
        </tbody>
      </Table>
      {hasGaps ? (
        <Alert variant="info" className="mt-4">
          Если вы обладаете навыками из непокрытых требований, добавьте их в резюме — это повысит степень
          соответствия.{' '}
          <Link to="/profile" className="font-medium text-primary underline underline-offset-2">
            Перейти в личный кабинет
          </Link>
        </Alert>
      ) : null}
    </Card>
  );
}
