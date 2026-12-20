import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { KVCachePage } from '../pages/KVCachePage';

vi.mock('../api/runtime', () => ({
  useRuntime: () => ({ status: { device: 'cpu', execution_mode: 'live_inference' } }),
}));

const idle = {
  num_blocks: 3, num_used: 0, num_free: 3, block_size: 32, reserved_blocks: 1,
  total_preemptions: 2, utilization: 0, block_owners: [null, null, null], tables: {},
};

function setup(snapshot: unknown) {
  const fetch = vi.fn(async () => Response.json(snapshot));
  vi.stubGlobal('fetch', fetch);
  const client = new QueryClient();
  render(<QueryClientProvider client={client}><KVCachePage /></QueryClientProvider>);
  return { fetch, client };
}

afterEach(() => vi.unstubAllGlobals());

describe('KV-Cache Explorer', () => {
  it('renders the complete grid and inspects each owner’s ordered block table without changing allocations', async () => {
    const owners = Array(260).fill(null);
    owners[258] = owners[0] = owners[17] = 31;
    owners[4] = 22;
    const { fetch } = setup({
      ...idle, num_blocks: owners.length, num_used: 4, num_free: 256, utilization: 4 / 260,
      block_owners: owners, tables: { 31: [258, 0, 17], 22: [4] },
    });
    const grid = await screen.findByRole('group', { name: 'Physical blocks' });
    expect(grid.children).toHaveLength(260);
    expect(grid.children[4]).toHaveAccessibleName('Block 4, Allocated, REQ-22');
    expect(screen.getByText('Free Blocks').parentElement).toHaveTextContent('256');
    expect(screen.getByText('Adaptive Reserved').parentElement).toHaveTextContent('1');
    expect(screen.getByText('1.5% utilization')).toBeVisible();

    fireEvent.pointerOver(grid.children[0]);
    const tip = screen.getByRole('tooltip');
    expect(tip).toHaveTextContent('Block 0');
    expect(tip).toHaveTextContent('REQ-31');
    expect(tip).toHaveTextContent('Logical position1');
    expect(tip).toHaveTextContent('32 tokens');
    fireEvent.pointerLeave(grid);
    expect(tip).not.toBeInTheDocument();

    const row = screen.getByRole('heading', { name: 'REQ-31' }).closest('article')!;
    const chips = within(row).getAllByRole('button');
    expect(chips.map(chip => chip.textContent)).toEqual(['258', '0', '17']);
    fireEvent.click(chips[0]);
    expect(grid.children[258]).toHaveAttribute('aria-pressed', 'true');
    expect(screen.getByText('Block Inspector').parentElement).toHaveTextContent('Block 258');
    expect(fetch).toHaveBeenCalledWith('/api/v1/kv-cache', { headers: expect.any(Object) });
    expect(fetch).toHaveBeenCalledTimes(1);
  });

  it('tracks the selected block and highlights only observed allocations', async () => {
    const { client } = setup(idle);
    const tile = await screen.findByRole('button', { name: 'Block 1, Free' });
    const animate = vi.fn();
    Object.assign(tile, { animate });
    fireEvent.click(tile);
    const inspector = screen.getByText('Block Inspector').parentElement;
    expect(inspector).toHaveTextContent('Not assigned');
    expect(animate).not.toHaveBeenCalled();
    client.setQueryData(['kv-cache'], {
      ...idle, num_used: 1, num_free: 2, utilization: 1 / 3, block_owners: [null, 5, null], tables: { 5: [1] },
    });
    await waitFor(() => expect(inspector).toHaveTextContent('REQ-5'));
    expect(animate).toHaveBeenCalledTimes(1);
    expect(screen.queryByText('All KV blocks are currently free.')).not.toBeInTheDocument();
    client.setQueryData(['kv-cache'], idle);
    expect(await screen.findByText('All KV blocks are currently free.')).toBeVisible();
    expect(inspector).toHaveTextContent('StatusFree');
    expect(animate).toHaveBeenCalledTimes(1);
  });

  it('never presents missing or stale ownership as an idle cache', async () => {
    const { client, fetch } = setup({ ...idle, block_owners: [] });
    expect(screen.getByText(/Awaiting KV-cache/)).toBeVisible();
    expect(await screen.findByText(/Block ownership information unavailable/)).toBeVisible();
    expect(screen.getByRole('button', { name: 'Block 1, Unavailable' })).toBeVisible();
    expect(screen.queryByText('All KV blocks are currently free.')).not.toBeInTheDocument();
    client.setQueryData(['kv-cache'], idle);
    expect(await screen.findByText('All KV blocks are currently free.')).toBeVisible();
    fetch.mockResolvedValueOnce(Response.json({ detail: 'Engine unavailable' }, { status: 503 }));
    await client.refetchQueries({ queryKey: ['kv-cache'] });
    expect(await screen.findByRole('alert')).toHaveTextContent('Engine unavailable');
    expect(screen.queryByText('All KV blocks are currently free.')).not.toBeInTheDocument();
    expect(screen.getByText('Allocated Blocks').parentElement).toHaveTextContent('—');
  });
});
