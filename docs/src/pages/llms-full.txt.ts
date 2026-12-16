import { document, pages } from '../agent-docs';

export async function GET() {
  return document(await pages());
}
