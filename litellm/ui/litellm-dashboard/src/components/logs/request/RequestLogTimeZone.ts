import { createContext, useContext } from "react";
import type { DateCellTimeZone } from "@/components/shared/table_cells/date_cell";

export const RequestLogTimeZone = createContext<DateCellTimeZone>("local");
export const useRequestLogTimeZone = () => useContext(RequestLogTimeZone);
