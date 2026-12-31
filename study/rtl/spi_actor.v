// Shrike-fi four-wire transport. SPI mode 0, MSB first, one clock domain.
module spi_actor #(
    parameter INPUTS_N = 44, WIDTH = 16,
    parameter SHIFT0 = 7, SHIFT1 = 9, SHIFT2 = 7
) (
    input wire sck, cs_n, mosi,
    output reg miso,
    output wire miso_en,
    output wire [11:0] read_addr, write_addr,
    input wire [7:0] read_data,
    output wire [7:0] write_data,
    output wire memory_write
);
    localparam COMMAND=0, CONFIG=1, INPUTS=2, WAIT_RESULT=3, RESPOND=4;
    localparam COEFF_BYTES = WIDTH * (INPUTS_N + WIDTH + 5) + 4 * (2 * WIDTH + 5) + 129;
    // Fixed wait rounded to whole bytes. The margin covers the final input handoff.
    localparam WAIT_BYTES = (11 * WIDTH * (INPUTS_N + WIDTH + 5) + 12 * (2 * WIDTH + 5) + 31) / 8;
    reg [2:0] state, rx_index;
    reg [7:0] rx, data_in;
    reg config_start, config_valid, load_valid;
    reg [12:0] byte_count;
    reg [2:0] result_count;
    reg [39:0] result_codes;
    reg [47:0] response;
    wire configured, result_valid;
    wire [7:0] result_data;
    assign miso_en = !cs_n;

    shrike_actor #(.INPUTS_N(INPUTS_N), .WIDTH(WIDTH), .SHIFT0(SHIFT0), .SHIFT1(SHIFT1), .SHIFT2(SHIFT2)) actor (
        .clk(sck), .reset(cs_n), .config_start(config_start), .config_valid(config_valid),
        .load_valid(load_valid), .data_in(data_in), .configured(configured),
        .load_ready(), .result_valid(result_valid), .result_data(result_data),
        .read_addr(read_addr), .write_addr(write_addr), .read_data(read_data),
        .write_data(write_data), .memory_write(memory_write)
    );

    wire [7:0] received = {rx[6:0], mosi};
    always @(posedge sck or posedge cs_n) begin
        if (cs_n) begin
            state <= COMMAND;
            rx_index <= 0;
            config_start <= 0;
            config_valid <= 0;
            load_valid <= 0;
            byte_count <= 0;
            result_count <= 0;
            result_codes <= 0;
            response <= 0;
        end else begin
            rx <= received;
            rx_index <= rx_index + 1'b1;
            config_start <= 0;
            config_valid <= 0;
            load_valid <= 0;
            if (result_valid) begin
                result_codes <= {result_codes[31:0], result_data};
                result_count <= result_count + 1'b1;
            end
            if (state == RESPOND)
                response <= response << 1;
            if (rx_index == 7) begin
                case (state)
                    COMMAND: begin
                        if (received == 8'h50) begin
                            config_start <= 1;
                            state <= CONFIG;
                        end else if (received == 8'h49 && configured) begin
                            state <= INPUTS;
                        end else begin
                            state <= RESPOND;
                            response <= {8'hE0, 40'd0};
                        end
                    end
                    CONFIG: begin
                        data_in <= received;
                        config_valid <= 1;
                        byte_count <= byte_count + 1'b1;
                        if (byte_count == COEFF_BYTES - 1) begin
                            state <= RESPOND;
                            response <= {8'hA5, 40'd0};
                        end
                    end
                    INPUTS: begin
                        data_in <= received;
                        load_valid <= 1;
                        byte_count <= byte_count + 1'b1;
                        if (byte_count == INPUTS_N-1) begin
                            state <= WAIT_RESULT;
                            byte_count <= 0;
                        end
                    end
                    WAIT_RESULT: begin
                        byte_count <= byte_count + 1'b1;
                        if (byte_count == WAIT_BYTES - 1) begin
                            state <= RESPOND;
                            // A successful full response has five captured results.
                            response <= result_count == 5 ? {8'hA5, result_codes}
                                                          : {8'hE1, 40'd0};
                        end
                    end
                    default: begin end
                endcase
            end
        end
    end

    // Drive each output bit on the opposite edge from the MCU sampling edge.
    always @(negedge sck or posedge cs_n)
        if (cs_n)
            miso <= 0;
        else
            miso <= response[47];
endmodule
