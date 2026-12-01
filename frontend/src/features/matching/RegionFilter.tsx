import { useState, type ComponentProps } from 'react';
import { Popover, PopoverButton, PopoverPanel } from '@headlessui/react';
import { ChevronDown } from 'lucide-react';
import type { Option } from '../../api/types';
import { Checkbox } from '../../components/ui/Checkbox';
import { Input, controlClasses } from '../../components/ui/Input';
import { cn } from '../../lib/cn';

interface RegionFilterProps extends Pick<ComponentProps<'button'>, 'id' | 'aria-describedby' | 'aria-invalid'> {
  options: Option[];
  value: string[];
  onChange: (codes: string[]) => void;
}

/** Выбор одного или нескольких регионов для подбора. */
export function RegionFilter({ options, value, onChange, ...props }: RegionFilterProps) {
  const [query, setQuery] = useState('');
  const search = query.trim().toLocaleLowerCase('ru').replaceAll('ё', 'е');
  const visible = options.filter((option) => option.name.toLocaleLowerCase('ru').replaceAll('ё', 'е').includes(search));
  const selected = new Set(value);
  const selectedName = value.length === 1 ? options.find((option) => option.code === value[0])?.name : undefined;
  const label = selectedName ?? (value.length ? `Выбрано: ${value.length}` : 'Все регионы');

  return (
    <Popover>
      <PopoverButton
        type="button"
        className={cn(controlClasses, 'flex items-center justify-between gap-2 text-left')}
        onClick={() => setQuery('')}
        {...props}
      >
        <span className="truncate" data-user-content={selectedName ? '' : undefined}>{label}</span>
        <ChevronDown aria-hidden="true" size={16} className="shrink-0 text-text-muted" />
      </PopoverButton>
      <PopoverPanel
        anchor="bottom start"
        className="z-40 mt-1 flex w-(--button-width) flex-col gap-3 rounded-md border border-border bg-surface p-3 shadow-raised"
      >
        <Input
          type="search"
          aria-label="Поиск региона"
          placeholder="Найти регион"
          value={query}
          onChange={(event) => setQuery(event.target.value)}
        />
        {value.length ? (
          <button type="button" onClick={() => onChange([])} className="self-start text-sm text-primary hover:underline">
            Снять выбор регионов
          </button>
        ) : null}
        <div className="max-h-60 space-y-2 overflow-y-auto">
          {visible.map((option) => (
            <Checkbox
              key={option.code}
              label={<span data-user-content>{option.name}</span>}
              checked={selected.has(option.code)}
              onChange={(event) =>
                onChange(event.target.checked ? [...value, option.code] : value.filter((code) => code !== option.code))
              }
            />
          ))}
          {visible.length === 0 ? <p className="text-text-muted">Регионы не найдены</p> : null}
        </div>
      </PopoverPanel>
    </Popover>
  );
}
